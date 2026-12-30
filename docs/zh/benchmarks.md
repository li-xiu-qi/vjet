# 基准实测

核心结论（真实硬件严格串行实测，4,096 条中英混合文本，`fp16`，`max_length=1024`，相对 Hugging Face 最差余弦相似度 `min_cos_vs_hf >= 0.99995`）：

- **`Qwen3-Embedding-0.6B` 提速 3.4x**：比长度排序的 Hugging Face 快 3.4 倍，峰值显存降低 **84.5%**（`1.5 GB` vs `10.1 GB`）。
- **超越 vLLM 与 TEI**：`BAAI/bge-m3` 比 vLLM 0.36 快 **+8.0%** 且冷启动快约 **6 倍**（`7.6 s` vs `45 - 50 s`）；HTTP 吞吐比 TEI 1.10 高 **+36% 到 +67%**。
- **CPU ONNX 超越 FastEmbed**：FP32 精度余弦 `1.0` 下比 FastEmbed 0.10 快 **+8.4%**。

![VJet 吞吐量、冷启动与显存占用对比图](/benchmark-overview-zh.svg)

## vs vLLM 与 SGLang（RTX 3080, x86_64）

权重从内存盘（`/dev/shm`）加载，严格串行，4,096 条文本，`fp16`，`max_length=1024`：

| 模型 | 后端 | 批量吞吐 | 在线 n=1 / 32 / 256 (ms) | 冷启动 | GPU 显存 | `min_cos_vs_hf` |
|---|---|---:|---|---:|---:|---:|
| `bge-m3` | HF Transformers（排序） | 407.5 texts/s | 15.9 / 350.8 / 1,511.1 | 7.65 s | 7,282 MB (torch 2,401) | 0.9999999 |
| `bge-m3` | vLLM 0.36.0 (`runner="pooling"`) | 510.6 texts/s | **10.1** / 88.2 / 539.2 | 45.61 s | 4,991 MB | 0.9999521 |
| `bge-m3` | SGLang 1.0.1 (`triton`, 关 radix cache) | 失败（`roberta.py:94`） | - | - | - | - |
| `bge-m3` | **VJet (packed)** | **551.5 texts/s (+8.0% vs vLLM)** | 23.7 / **75.8** / **490.4** | **7.67 s（快约 6 倍）** | **4,896 MB (torch 1,316)** | **0.9999750** |
| `Qwen3-Embedding-0.6B` | HF Transformers（排序） | 70.7 texts/s | 44.0 / - / 9,897.6 | 9.24 s | 15,348 MB (torch 10,079) | 0.9999998 |
| `Qwen3-Embedding-0.6B` | SGLang 1.0.1 (`triton`, `disable_radix_cache=True`) | 368.4 texts/s | 18.8 / 121.6 / 834.1 | 45.68 s | 12,944 MB | 0.9999848 |
| `Qwen3-Embedding-0.6B` | vLLM 0.36.0 (`runner="pooling"`) | **379.3 texts/s** | 13.2\* / 63.9\* / 345.1\* | 49.89 s | 15,127 MB | 0.9999895 |
| `Qwen3-Embedding-0.6B` | **VJet (packed + Triton)** | **370.6 - 378.9 texts/s** | 27.0 / **115.8** / 837.9 | **7.64 s（快约 6.5 倍）** | **5,190 MB (torch 1,533)** | **0.9999941** |

\* vLLM 0.36.0 默认开启 `enable_prefix_caching=True`，重复的在线批次会命中 KV 前缀缓存。SGLang 关闭 radix cache 后在线延迟（`121.6 / 834.1 ms`）与 VJet（`115.8 / 837.9 ms`）接近。

## Qwen3-Embedding-0.6B（NVIDIA GB10）

`last` 池化，`fp16`，`max_length=1024`，4,096 条文本：

| 后端 | 模式 | 批量吞吐 | 在线 n=1 (ms) | 在线 n=32 (ms) | 在线 n=256 (ms) | 峰值显存 (MB) | `min_cos_vs_hf` |
|---|---|---:|---:|---:|---:|---:|---:|
| HF Transformers (`sdpa`, 未排序, `bs=64`) | 进程内 | 61.4 texts/s | 45.4 | 816.0 | 9,100.0 | 10,129 | 0.9999942 |
| HF Transformers (`sdpa`, 长度排序, `bs=64`) | 进程内 | 214.9 texts/s | 33.3 | 810.7 | 4,080.3 | 10,066 | 0.9999927 |
| Sentence-Transformers 6.3.0 (`lasttoken`, `bs=64`) | 进程内 | 216.2 texts/s | 38.0 | 795.9 | 4,012.8 | 3,026 | 0.9999921 |
| VJet (`use_packed=False`, `bs=64`) | 进程内 | 60.8 texts/s | 47.9 | 812.7 | 9,122.2 | 10,130 | 0.9999921 |
| VJet (`packed`, 无 Triton 融合, `mt=8192`) | 进程内 | 329.9 texts/s | 47.4 | 114.1 | 899.4 | 1,541 | 0.9999939 |
| **VJet (`packed` + Triton 融合, `mt=8192`)** | **进程内** | **731.7 texts/s** | **13.1** | **59.5** | **410.3** | **1,557** | **0.9999934** |
| VJet (`packed` + Triton 融合, `mt=16384`) | 进程内 | 736.9 texts/s | 12.7 | 58.4 | 406.4 | 1,947 | 0.9999934 |
| VJet (`packed` + Triton 融合, `mt=32768`) | 进程内 | 742.2 texts/s | 14.4 | 61.9 | 401.7 | 2,723 | 0.9999934 |
| 本地 TEI v1.10.1 (`--max-batch-tokens 8192`) | HTTP `/embed` | 395.1 texts/s | 25.2 | 139.1 | 763.8 | - | 0.9999926 |
| 本地 TEI v1.10.1 (`--max-batch-tokens 32768`) | HTTP `/embed` | 390.6 texts/s | 27.1 | 139.5 | 786.2 | - | 0.9999926 |
| VJet (`server`, 标准库 `json`) | HTTP `/embed` | 545.1 texts/s | 16.0 | 76.2 | 527.3 | - | 0.9999934 |
| **VJet (`server`, `orjson` + `return_tensors="np"`)** | **HTTP `/embed`** | **661.0 texts/s** | **13.7** | **63.4** | **432.4** | - | **0.9999934** |

- **HTTP 对比 TEI**：开启 `orjson` 后为 **661.0 vs 395.1 texts/s（+67.3%）**，标准库 `json` 为 `545.1 texts/s`（+38.0%）；n=32 延迟降低 **54.4%**（`63.4` vs `139.1 ms`）。
- **消融数据**：单独开启 packed `varlen_attn` 从 `60.8` 提到 `329.9 texts/s`；叠加融合 Triton 算子后升至 `731.7 texts/s`（比 HF 排序快 **3.4x**，峰值显存降 **84.5%**）。

## BAAI/bge-m3（NVIDIA GB10）

`cls` 池化，`fp16`，`max_length=1024`，4,096 条文本：

| 后端 | 模式 | 批量吞吐 | 在线 n=1 (ms) | 在线 n=32 (ms) | 在线 n=256 (ms) | 峰值显存 (MB) | `min_cos_vs_hf` |
|---|---|---:|---:|---:|---:|---:|---:|
| HF Transformers (`sdpa`, 未排序, `bs=64`) | 进程内 | 223.0 texts/s | 7.4 | 191.1 | 1,678.5 | 2,467 | 0.9999999 |
| HF Transformers (`sdpa`, 长度排序, `bs=64`) | 进程内 | 707.1 texts/s | 8.5 | 189.4 | 797.5 | 2,433 | 0.9999999 |
| Sentence-Transformers 6.3.0 (`sdpa`, `bs=64`) | 进程内 | 703.5 texts/s | 9.9 | 190.5 | 793.6 | 2,385 | 0.9999999 |
| VJet (`use_packed=False`, `bs=64`) | 进程内 | 221.5 texts/s | 9.4 | 189.6 | 1,678.4 | 2,470 | 0.9999999 |
| **VJet (`packed`, `mt=8192`)** | **进程内** | **1,058.3 texts/s** | **9.4** | **38.9** | **253.5** | **1,342** | **0.9999585** |
| VJet (`encode_hybrid` 三路, Python list) | 进程内 | 164.7 texts/s | 14.4 | 203.4 | 1,463.2 | 1,512 | 0.9999585 |
| **VJet (`encode_hybrid` 三路, `return_tensors="np"`)** | **进程内** | **365.5 texts/s** | **11.6** | **102.6** | **728.1** | **1,513** | **0.9999585** |
| 本地 TEI v1.10.1 (`--max-batch-tokens 8192`) | HTTP `/embed` | 699.3 texts/s | 17.0 | 79.7 | 356.8 | - | 0.9998694 |
| 本地 TEI v1.10.1 (`--max-batch-tokens 32768`) | HTTP `/embed` | 730.4 texts/s | 16.9 | 81.9 | 346.9 | - | 0.9998694 |
| VJet (`server`, 标准库 `json`) | HTTP `/embed` | 720.8 texts/s | 10.6 | 55.7 | 362.9 | - | 0.9999585 |
| **VJet (`server`, `orjson` + `return_tensors="np"`)** | **HTTP `/embed`** | **952.8 texts/s** | **10.7** | **42.8** | **272.1** | - | **0.9999585** |

- **进程内对比 ST 6.3.0**：**1,058.3 vs 703.5 texts/s（+50.4%）**，峰值显存低 **43.7%**（`1,342` vs `2,385 MB`）。
- **HTTP 对比 TEI**：**952.8 vs 699.3 texts/s（比 `mt=8192` 快 +36.3%，比 `mt=32768` 快 +30.4%）**。
- **单次前向三路混合**：`return_tensors="np"` 比 Python float 列表快 **2.22x**（`365.5` vs `164.7 texts/s`）。

## 重排与多模态

### 交叉编码器重排（`bge-reranker-v2-m3`，fp16，`max_length=512`，128 条文档，`bs=32`）

| 模式 | 中位延迟 | 吞吐 | 峰值显存 | `max_abs_diff` |
|---|---:|---:|---:|---:|
| `CrossEncoderReranker` (`sort_by_length=False`) | 477.8 ms | 267.9 docs/s | 1,444 MB | 0.0（参考） |
| **`CrossEncoderReranker` (`sort_by_length=True`, 默认)** | **309.2 ms** | **413.9 docs/s (+54.5%)** | **1,444 MB** | **0.0** |

### 多模态（`jinaai/jina-embeddings-v4`，bf16，GB10）

| 任务 | 批量 / 数量 | 中位延迟 | 吞吐 | 峰值显存 | 与官方对比 |
|---|---|---:|---:|---:|---:|
| 文本单向量（2048 维） | 32 texts (`bs=16`) | 3,552.9 ms | 9.01 texts/s | 11,560 MB | `0.99999994` |
| 文本多向量（128 维/token） | 32 texts (`bs=16`) | 3,576.2 ms | 8.95 texts/s | 11,560 MB | 完全一致 |
| 图像单向量（512x512，2048 维） | 8 images (`bs=4`) | 3,481.9 ms | 2.30 imgs/s | 8,656 MB | `1.0` |
| 图像多向量（512x512，128 维/token） | 8 images (`bs=4`) | 3,807.0 ms | 2.10 imgs/s | 8,656 MB | 完全一致 |

## CUDA 与 AMD ROCm 对比及 Qwen2

### CUDA vs ROCm（4,096 条语料，`fp16`，`max_length=1024`）

AMD ROCm（`torch 2.9.1+rocm7.13.0`）缺少 `torch.nn.attention.varlen` 时自动走按长度排序 padded 路径，配合 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` 开启 AOTriton：

| 模型 | 平台与 GPU | 执行路径 | 批量吞吐 | 在线 n=1 (ms) | 在线 n=32 (ms) | 在线 n=256 (ms) | 峰值显存 | `min_cos_vs_hf` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bge-m3` | NVIDIA RTX Spark / GB10 | Packed `varlen_attn` | 1,058.3 texts/s | 9.4 | 38.9 | 253.5 | 1,342 MB | 0.9999585 |
| `bge-m3` | AMD Radeon 8060S (ROCm + AOTriton) | 按长度排序 padded | 330.5 texts/s | 7.5 | 436.6 | 1,882.7 | 2,524 MB | 0.9999418 |
| `Qwen3-Embedding-0.6B` | NVIDIA RTX Spark / GB10 | Packed `varlen_attn` + Triton | 731.7 texts/s | 13.1 | 59.5 | 410.3 | 1,557 MB | 0.9999934 |
| `Qwen3-Embedding-0.6B` | AMD Radeon 8060S (ROCm + AOTriton) | 按长度排序 padded | 124.9 texts/s | 18.8 | 1,448.0 | 6,965.5 | 10,362 MB | 0.9999893 |

ROCm 重排核验：`bge-reranker-v2-m3` logits 余弦 `1.0`、`max_abs_diff = 0.0`，吞吐 **284.3 docs/s**（`bs=64`，512 条文档）；BGE-M3 ColBERT MaxSim 全样例自检索 Top-1 命中。

### Qwen2 `PackedAdapter` 加速比（256 条文本，fp16，`max_length=1024`，GB10）

| 模型 | Padded (ms) | Packed `varlen_attn` (ms) | 加速比 | `min_cos_vs_padded` |
|---|---:|---:|---:|---:|
| `BAAI/bge-code-v1` (Qwen2 1.5B) | 3,183.5 | **1,292.4** | **2.46x** | 0.9999923 |
| `jinaai/jina-code-embeddings-0.5b` (Qwen2 0.5B) | 1,349.7 | **518.8** | **2.60x** | 0.9999321 |

## CPU ONNX 对比 FastEmbed

在 `bge-small-zh-v1.5`（512 条）和 `bge-reranker-v2-m3`（64 条文档）上测得，`onnxruntime 1.32.0`，配置为 `enable_mem_pattern=False`、物理核 `intra_op_num_threads` 与 `max_batch_tokens` 预算切分：

| 平台 | 模型 | 变体 | 体积 | 吞吐 | 与 PyTorch FP32 精度对比 |
|---|---|---|---:|---:|---|
| ARM64 Spark CPU | `bge-small-zh-v1.5` | ONNX FP32 | 90.4 MB | **303.7 texts/s** | `min_cos=0.9999999` |
| ARM64 Spark CPU | `bge-small-zh-v1.5` | ONNX INT8 | 22.8 MB (-75%) | **605.9 texts/s** | `min_cos=0.9427` |
| ARM64 Spark CPU | `bge-reranker-v2-m3` | ONNX FP32 / INT8 | ~2.1 GB / 543.3 MB | **7.7 / 23.8 docs/s** | `max_diff=1.3e-5` / `0.783` |
| AMD x86_64 集群 CPU | `bge-small-zh-v1.5` | ONNX FP32 / INT8 | 90.5 / 22.8 MB | **506.1 / 662.8 texts/s** | `0.9999999` / `0.9411` |
| x86_64 笔记本 CPU (5900HX) | `bge-small-zh-v1.5` | **VJet ONNX FP32 / INT8** | 90.5 / 22.8 MB | **92.0 / 132.2 texts/s** | **与 FastEmbed 1.0** (FP32) |
| x86_64 笔记本 CPU (5900HX) | `bge-small-zh-v1.5` | Qdrant FastEmbed 0.10.0 | 90.5 / 22.8 MB | 84.9 / 153.0 texts/s | 参考基准 |

VJet ONNX FP32 在余弦 `1.0` 下比 FastEmbed FP32 快 **+8.4%**。未做校准的动态 INT8 量化可缩小 75% 体积并提速 1.3x - 3.3x，但在小 BERT 上最差余弦偏移约 `0.06`；要求 `min_cos > 0.999` 时建议选 FP32 ONNX。

## 复现环境与原始数据

以下实测的完整原始 JSON 日志均归档在 [`benchmarks/results/`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results)，可直接核验或用 `benchmarks/` 脚本复现。

### 硬件环境与原始 JSON 日志

| 平台 | 硬件与软件环境 | 测试内容 |
|---|---|---|
| NVIDIA RTX Spark (GB10) | ARM64 (`aarch64`), CUDA 13.0, `torch 2.14.1+cu130` | 主 CUDA 基准机（4,096 条中英混合文本，中位 95 字符，p90 206 字符） |
| 第二台 RTX Spark | ARM64 (`aarch64`), CUDA 13.2, `torch 2.16.0+cu132` | 全新 WSL2 跨机复现（1,024 条文本） |
| 笔记本 x86_64 GPU | RTX 3080 Laptop 16 GB, WSL2, `torch 2.14.0+cu130`, `vllm 0.36.0`, `sglang 1.0.1` | 与 vLLM / SGLang 同机对比 |
| AMD Radeon 8060S | RDNA 3.5, ROCm `torch 2.9.1+rocm7.13.0` | ROCm 回退与 AOTriton |
| CPU 平台 | ARM64 Spark, AMD x86_64 集群, Intel/AMD 笔记本 | ONNX Runtime FP32 / INT8（`onnxruntime 1.32.0`） |

原始结果 JSON 归档在 [`benchmarks/results/`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results)：
- [`rtx-spark-1-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx-spark-1-1227.json)
- [`rtx-spark-2-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx-spark-2-1227.json)
- [`rtx3080-vllm-sglang-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx3080-vllm-sglang-1227.json)
- [`rocm-1227/amd_4096_results.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rocm-1227/amd_4096_results.json) 与 [`rocm-1227/amd_rerank_bge_colbert_rocm_1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rocm-1227/amd_rerank_bge_colbert_rocm_1227.json)
- [`onnx-1227/onnx_vs_fastembed_x86_1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/onnx-1227/onnx_vs_fastembed_x86_1227.json)

### 跨机复现（第二台 RTX Spark，全新 WSL2）

`Ubuntu 24.04` WSL2（`torch 2.16.0+cu132`，`transformers 4.57.3`），1,024 条混合语料，`fp16`，`max_length=1024`：

| 指标 | 同机 HF | VJet | 收益 / 精度 |
|---|---:|---:|---|
| Qwen3-0.6B 批量吞吐（HF 排序 / 未排序） | 180.1 / 121.4 texts/s | **423.8 texts/s** | **2.35x / 3.49x** |
| Qwen3-0.6B 在线 n=1 / n=32 / n=256 | 30.4 / 252.4 / 2,104.1 ms | **11.5 / 73.4 / 586.1 ms** | **快 2.6x / 3.4x / 3.6x** |
| Qwen3-0.6B `min_cos_vs_hf` | - | **0.9999970** | 峰值显存 2,724 MB |
| BGE-M3 稠密吞吐 / `min_cos_vs_hf` | - | **892.9 texts/s / 0.9999922** | 稀疏与 ColBERT 已核对 |
| `bge-reranker-v2-m3`（128 条文档，`bs=64`） | `cos=1.0`, `max_abs_diff=0.0` | 1,370.6 docs/s | logits 完全一致 |
