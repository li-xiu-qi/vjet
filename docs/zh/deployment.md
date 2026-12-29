# 部署、调优与排障

本页整理了硬件与后端选型、吞吐调优开关、离线与国内镜像配置，以及常见报错的排查方式。

## 1. 硬件与后端选型

| 运行环境 | 推荐后端 | 安装 extra | 关键行为 |
|---|---|---|---|
| NVIDIA CUDA GPU | `EmbeddingEngine` / `CrossEncoderReranker`（`--backend torch`） | `.[torch,kernels,http]` | 支持的架构（`qwen3`、`qwen2`、CLS `xlm-roberta`）走打包 `varlen_attn` + 融合 Triton 算子，其余自动回退到按长度排序的 padded 路径 |
| AMD ROCm GPU | `EmbeddingEngine` / `CrossEncoderReranker`（`--backend torch`） | `.[torch,http]` | 无 `torch.nn.attention.varlen` 时自动走按长度排序 padded 路径；RDNA 3.5 请设 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` 开启 AOTriton |
| 纯 CPU / 端侧 / DirectML | `OnnxEmbeddingEngine` / `OnnxReranker`（`--backend onnx`） | `.[onnx,http]` | 存在 `tokenizer.json` 时完全不依赖 `torch` 和 `transformers`，适合轻量部署 |

## 2. 性能调优清单

### PyTorch CUDA（`EmbeddingEngine`）
- **保持默认的 `use_packed=True`**：变长文本批量下，packed 执行加 Triton 融合在 `Qwen3-Embedding-0.6B` 上比长度排序的 Hugging Face 快 **3.4 倍**，峰值显存低 **84.5%**。
- **按需调整 `max_tokens`（默认 `8192`）**：调到 `16384` 或 `32768` 在 GB10 上大约多 1% 批吞吐，但峰值显存会从 `1.5 GB` 涨到 `2.7 GB`。除非 profile 明确显示 kernel 启动开销占主导，否则保持 `8192` 即可。
- **尽量用 `return_tensors="np"`**：省去把向量矩阵转成嵌套 Python 列表的开销。在三路 `encode_hybrid` 下，`return_tensors="np"` 比返回 Python 列表快 **2.22 倍**。

### HTTP 服务（`vjet serve`）
- **安装 `orjson`（`pip install -e ".[http]"`）**：`vjet serve` 会直接把 NumPy 数组序列化成 JSON。在 GB10 上，加装 `orjson` 后 `Qwen3-0.6B` HTTP 吞吐从 `545.1` 提到 `661.0 texts/s`（+21%），`bge-m3` 从 `720.8` 提到 `952.8 texts/s`（+32%）。
- **合理设置 `--max-queue`（默认 `128`，`0` 为不限）**：限制同时执行推理的 POST 请求数，过载时立刻返回 `429 rate_limit_error`，避免客户端干等超时。
- **线上建议开启 `--access-log` 和 `--api-key`（或 `VJET_API_KEY`）**：`/health` 始终免鉴权，可直接接容器存活探针。

### ONNX Runtime CPU（`OnnxEmbeddingEngine` / `OnnxReranker`）
- **FP32 与 INT8 的取舍**：未做校准的动态 INT8（`quantize_int8=True`）可以把模型缩小约 75%、CPU 提速 1.3x 到 3.3x，但在小 BERT 上最差余弦偏移约 `0.06`（`min_cos` 约 `0.94`）。对精度有严格要求（`min_cos > 0.999`）时，请指定 FP32 模型（`onnx_path="./model_dir/model.onnx"`）。
- **线程与 token 预算**：`OnnxEmbeddingEngine` 默认把 `intra_op_num_threads` 设为物理核数、关闭 `enable_mem_pattern`（防止变长输入导致内存暴涨），并按 `max_batch_tokens=4096` 切分批次。只有在同一台机器上拉起多个并发进程时才需要手动调小 `intra_op_num_threads`。

## 3. 离线部署与国内镜像

- **Python 类默认 `local_files_only=True`**（`EmbeddingEngine`、`CrossEncoderReranker`、`SentenceEncoder`）：除非显式传 `local_files_only=False`，否则绝不访问网络。
- **CLI 子命令默认允许联网**：离线环境请给 `vjet encode`、`vjet rerank`、`vjet serve` 加上 `--local-files-only`。
- **ONNX 引擎只读本地目录**：先在有网/有 PyTorch 的环境用 `export_onnx_model(...)` 导出，再把整个输出目录（大于 2 GB 时包含 `model.onnx.data`）拷贝到目标机。
- **国内网络拉取 Hugging Face 权重**：下载模型或运行 `export_onnx_model` / CLI 前，先设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`。

## 4. 常见报错排查

| 报错或现象 | 常见原因 | 解决办法 |
|---|---|---|
| `OSError` 提示本地缓存未命中 | Python 引擎默认 `local_files_only=True`，且本地没有缓存该 Hub 仓库 | 传 `local_files_only=False` 允许下载，或改为本地模型目录路径 |
| 给 `OnnxEmbeddingEngine` / `OnnxReranker` 传 Hub ID 报 `ValueError` | ONNX 引擎只加载包含 `.onnx` 文件的本地目录 | 先在 `.[export]` 环境运行一次 `export_onnx_model(hub_id, "./out-onnx", local_files_only=False)`，再加载 `./out-onnx` |
| `ModuleNotFoundError` 提示缺少某个 extra | 对应后端的可选依赖尚未安装 | 按报错提示安装对应 extra，例如 `pip install -e ".[torch]"` 或 `pip install -e ".[onnx]"` |
| `EmbeddingClient.rerank` 报 `RuntimeError: ... reranking not available` | 启动 `vjet serve` 时未传 `--rerank-model` | 重启 `vjet serve` 并加上 `--rerank-model /path/to/reranker` |
| 调用 `encode_sparse` / `encode_colbert` 报 `ValueError` | 模型目录里缺少 `sparse_linear.pt` 或 `colbert_linear.pt` | 使用支持对应能力的模型（如 `BAAI/bge-m3`），或显式传入 `sparse_weight_path` / `colbert_weight_path` |
| `OnnxEmbeddingEngine` 实际加载了 INT8 而不是 FP32 | 自动发现优先选 `model_quantized.onnx` 和 `model_int8.onnx` | 显式传入 `onnx_path="./dir/model.onnx"` |
| AMD RDNA 3.5 上 ROCm 吞吐偏低 | 未开启实验性 AOTriton 注意力实现 | 运行前设置 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` |
