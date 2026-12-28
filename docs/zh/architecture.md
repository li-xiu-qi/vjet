# 架构设计

VJet 按四层划分，让模型配置、打包算子、向量后处理与 HTTP 服务可以各自演进。下面的名字严格对应 `src/vjet/` 里的真实模块与符号：第 3 层没有额外的抽象 Head 基类，而是由编排层直接调用的函数和独立封装类。

```text
Layer 4: 对外接口与服务层
  EmbeddingEngine (engine.py) · CrossEncoderReranker (rerank.py) · MultiModalEncoder (multimodal.py)
  SentenceEncoder (st_compat.py) · cli.py (vjet serve / encode) · server.py (HTTP 路由)
Layer 3: 池化、向量后处理与重排封装
  pooling.py (cls/mean/last_token 池化及其 packed 版本) · sparse.py (aggregate_sparse, sparse_dot)
  colbert.py (线性头加载、encode_colbert_tokens、maxsim) · rerank.py · multimodal.py
Layer 2: 执行后端与算子分发
  backends.py (PackedAdapter 注册表、resolve_packed_adapter、call_adapter_forward)
  varlen.py (内置 qwen3 / qwen2 / xlmr packed 前向、budget_packs)
  kernels/qwen3.py (Triton RMSNorm / rotary / SwiGLU) · onnx_backend.py (ONNX Runtime 引擎)
Layer 1: 模型配置与批处理工具
  profiles.py (ModelProfile dataclass、register_profile_builder、load_local_profile、
               1_Pooling 通用回退) · batching.py (长度排序与 token 预算切分)
```

## Layer 1：模型配置注册表（`profiles.py`）

- `ModelProfile` 是不可变 dataclass，集中描述模型的 `family`、`model_type`、`pooling`（`cls` / `mean` / `last`）、`causal`、`query_prefix`、`document_prefix`、`normalize`、`supports_sparse`、`dtype`、`max_length` 和 `trust_remote_code`。
- `register_profile_builder(model_type, builder)` 把 Hugging Face `config.json` 里的 `model_type` 映射到对应的配置构建函数，外部扩展不需要改 `profiles.py`。
- 遇到未注册的 `model_type` 时，如果模型目录里有 `1_Pooling/config.json`，就回退到通用 Profile；否则抛出 `ValueError`。

## Layer 2：执行后端与算子分发（`backends.py`, `varlen.py`, `onnx_backend.py`）

- `PackedAdapter` 是不可变 dataclass，包含以下字段：
  - `name`：注册名（如 `"qwen3"`）。
  - `pooling_position`：`"last"` 或 `"first"`。
  - `forward_pack`：`(model, tokenizer, id_lists, *, use_fused_rotary=..., max_tokens=...) -> Tensor(total_tokens, hidden)`。
  - `model_types`：显式匹配的 `model_type` 元组（如 `("xlm-roberta",)`）；为空时按 `profile.family == name` 或 `profile.model_type == name` 匹配。
  - `pooling`：可选的池化约束（例如 XLM-R packed 只支持 `"cls"`）。
  - `supports_remote_code`：设为 `False` 时跳过需要 `trust_remote_code` 的模型（XLM-R packed 为 `False`）。
  - `install_kernels`：可选的 `(model, *, use_fused_norm, use_fused_swiglu) -> restore_fn` 算子替换作用域。
  - `supports_fused_rotary`：硬件支持时启用融合 rotary。
- **注册表分发**：`resolve_packed_adapter(profile)` 遍历 `_PACKED_ADAPTERS.values()` 并调用 `adapter.matches(profile)`，避免在核心逻辑里写硬编码的 `if/elif` 模型分支。调用顶层导出的 `register_packed_adapter(name, adapter)`，就能让新架构接入 packed 路径。
- **打包执行**：`EmbeddingEngine._encode_packed_core` 每次请求只按 `(max_tokens, batch_size)` 分组一次，直接调用适配器的 `forward_pack`，避免重复分批和不必要的 Python 列表转换。Triton 算子替换放在 `self._infer_lock` 保护的 `try/finally` 中，确保并发调用互不干扰且退出时一定恢复原状。
- **硬件自动回退**：`_supports_packed()` 会检查 CUDA 可用性、`has_varlen_attn()` 和适配器匹配结果。在 ROCm（无 `varlen`）、CPU 或暂不支持 packed 的模型上，自动切到按长度排序的 padded 路径。
- **ONNX Runtime 后端（`onnx_backend.py`）**：当目录存在 `tokenizer.json` 且安装了 `tokenizers` 时，`OnnxEmbeddingEngine` 和 `OnnxReranker` 直接用 Rust `tokenizers.Tokenizer` 分词，完全不导入 `torch` 或 `transformers`；否则才回退到 `transformers.AutoTokenizer`。运行时默认关闭 `enable_mem_pattern`，把 `intra_op_num_threads` 设为物理核数，并按 `max_batch_tokens` 切分批次。导出函数 `export_onnx_model` 是独立入口，需要安装 `pip install -e ".[export]"`。

## Layer 3：池化与向量后处理（`pooling.py`, `sparse.py`, `colbert.py`, `rerank.py`, `multimodal.py`）

- `pooling.py`：纯 PyTorch 实现的 `cls_pool`、`last_token_pool`、`mean_pool` 以及对应的 packed 版本。
- `sparse.py`：纯标准库实现的 `aggregate_sparse`（对引擎做完 ReLU 的权重按 token id 取最大值，跳过特殊和填充 token）与 `sparse_dot`，方便引擎和纯标准库单测共用。
- `colbert.py`：`load_colbert_head`（加载 `colbert_linear.pt` 为无偏置 `Linear`）、`encode_colbert_tokens` 和 `maxsim_score(s)`。`colbert_linear` 和 `sparse_linear` 是直接挂在 `EmbeddingEngine` 上的 `torch.nn.Linear`，不额外套壳。
- `rerank.py`：`CrossEncoderReranker` 统一封装序列分类重排（原始 logit）和 CausalLM Yes/No 重排（概率）。

## Layer 4：对外接口、CLI 与 HTTP（`engine.py`, `server.py`, `cli.py`, `st_compat.py`）

- `EmbeddingEngine` 编排 dense、sparse、ColBERT 和 hybrid 推理，内部由 `threading.RLock` 保护（`thread_safe = True`）；传入 `return_tensors="np"` 或 `"pt"` 可直接拿到数组或张量。
- `SentenceEncoder`（`st_compat.py`）把 `EmbeddingEngine` 包装成 Sentence-Transformers 风格接口，方便老项目迁移。
- `server.py` 基于标准库 `ThreadingHTTPServer`（HTTP/1.1 keep-alive），提供以下路由：
  - OpenAI `/v1/embeddings`（支持 `encoding_format` float/base64、`dimensions`、`usage`）
  - TEI `/embed`（支持 `sparse`、`colbert`、`multi_vector`、`sparse_output`、`images`）
  - TEI `/rerank`（纯数组 `[{"index", "score", "text"?}]`）和 Cohere/Jina `/v1/rerank`（`{"model", "results": [{"index", "relevance_score", "document"?}]}`）
  - `/health`（免鉴权）、`/info`、`/metrics`、`/v1/models`。
- 安装可选 `[http]`（`orjson`）后直接序列化 NumPy 数组（`OPT_SERIALIZE_NUMPY | OPT_NON_STR_KEYS`）；未安装时自动回退到标准库 `json`。
- 服务端未预期异常只在 stderr 打印完整堆栈，HTTP 响应统一返回 `500 {"error": {"message": "Internal server error", "type": "server_error"}}`，不会向客户端暴露内部异常细节或本机路径。
