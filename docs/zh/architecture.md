# 架构设计

VJet 的架构只围绕一件事：**在不引入重型大模型生成运行时的前提下，把每 GB 显存上的向量与重排吞吐压到极致**。

![VJet 四层架构图](/architecture-diagram-zh.jpg)

## 为什么 VJet 能提速 3.4 倍、省掉 84% 显存

传统向量推理方案往往把大量 GPU 算力浪费在三个地方：

1. **变长文本的填充浪费**：真实 RAG 语料里既有 20 字的标题，也有 800 字的正文。常规 padded 批处理会把整批都补齐到最长那条，大量注意力计算和激活显存全白白花在无意义的 pad token 上。
2. **小算子启动与显存带宽瓶颈**：`0.3B - 1.5B` 级别的向量模型算力密度不高，未融合的 RMSNorm、RoPE 和 SwiGLU 每层要发起几十次小 kernel 调用，瓶颈卡死在显存读写带宽上。
3. **通用 LLM 引擎的运行时包袱**：vLLM、SGLang 等引擎为自回归解码预留了大块 KV cache 显存池和复杂调度器，冷启动动辄 45 秒以上，但单次前向的向量和重排模型根本用不到这些机制。

VJet 通过四层精简架构把这三个瓶颈逐一拆掉。

## Layer 1：模型配置与批处理

- **声明式模型配置（`profiles.py`）**：用不可变 `ModelProfile` 统一描述每种模型的池化方式（`cls` / `mean` / `last`）、注意力方向（双向或因果）、查询/文档前缀、默认精度与归一化规则。
- **免改源码扩展**：调用 `register_profile_builder(model_type, builder)` 即可接入新架构；带标准 `1_Pooling/config.json` 的未登记模型也能自动适配运行。
- **长度排序与 Token 预算组批（`batching.py`）**：按文本长度和 `max_tokens` 预算动态打包，让每次 GPU 前向都跑在高效区间，算完自动还原原始顺序。

## Layer 2：执行后端与算子加速（推理性能核心）

- **声明式适配器分发（`backends.py`）**：`resolve_packed_adapter(profile)` 自动将支持的架构（`qwen3`、`qwen2`、CLS `xlm-roberta`）路由到打包执行路径，无硬编码模型分支。
- **CUDA 无填充打包 `varlen_attn` + 融合 Triton 算子（`varlen.py`, `kernels/qwen3.py`）**：把同一预算包里的变长序列拼成一条无填充扁平张量，用 `cu_seqlens` 区分样本边界，彻底消除 pad 计算；在 Qwen3 上叠加融合 Triton RMSNorm、RoPE 和 SwiGLU 后，吞吐进一步翻倍（GB10 上从 `329.9` 提到 `731.7 texts/s`），峰值显存从 `10.1 GB` 压到 `1.5 GB`。
- **跨硬件自动适配**：在没有 `varlen_attn` 的 AMD ROCm 或 CPU 上，自动切到按长度排序的 padded 路径（ROCm 支持 AOTriton 加速）。
- **零 PyTorch ONNX 后端（`onnx_backend.py`）**：结合 `onnxruntime` 与 Rust `tokenizers`，关闭 `enable_mem_pattern` 防止变长输入引起内存暴涨，并将线程数自动对齐物理 CPU 核数。

## Layer 3：池化与向量后处理

- **`pooling.py`**：直接从打包后的扁平张量（`cu_seqlens`）或常规批次中提取 CLS、mean 或 last-token 向量。
- **`sparse.py`**：纯标准库实现稀疏词权重聚合（`aggregate_sparse`）与点积打分（`sparse_dot`），下游服务无需导入 PyTorch 即可算分。
- **`colbert.py`**：将 token 隐状态投影为 ColBERT 多向量（`encode_colbert_tokens`）并计算 `maxsim_score`。通过 `encode_hybrid`，稠密、稀疏和 ColBERT 共享同一次骨干前向，只付一次 Transformer 计算成本。

## Layer 4：对外接口、CLI 与 HTTP 服务

- **Python 接口（`engine.py`, `rerank.py`, `multimodal.py`, `st_compat.py`）**：线程安全（`threading.RLock`），支持 `with` 自动回收资源；通过 `return_tensors="np"` / `"pt"` 直出数组或张量，消除 Python 列表转换开销。
- **HTTP 服务与客户端（`server.py`, `client.py`）**：基于标准库 `ThreadingHTTPServer` 实现 HTTP/1.1 keep-alive，兼容 OpenAI `/v1/embeddings`、TEI `/embed` 与 `/rerank`、Cohere/Jina `/v1/rerank`，并提供 `/health`、`/info`、`/metrics` 和 `/v1/models`。配合可选 `orjson`，NumPy 数组直出 JSON，HTTP 吞吐再提 `+21%` 到 `+32%`。
