# 基准实测

以下数据均在真实硬件上逐个串行测得（同一时刻 GPU 上只跑一个后端进程或服务），并且每组测试都记录了与同机 Hugging Face fp16 基准的**最差余弦相似度（`min_cos_vs_hf`）**，不只报平均值。

![VJet 吞吐量、冷启动与显存占用对比图](/benchmark-overview-zh.svg)

## 测试口径说明

1. **单卡一次只跑一个后端**：避免多个服务争抢算力、显存带宽和激活显存。
2. **不同后端分进程测试**：隔离 `transformers` 版本差异。
3. **吞吐与精度一起公布**：每组 `texts/s` 都标明精度、`max_length`、batch/token 预算和 `min_cos_vs_hf`。
4. **区分进程内和 HTTP 吞吐**：HTTP 数据包含 JSON 编解码与网络传输开销；配合可选 `orjson`（`pip install -e ".[http]"`）与 `return_tensors="np"` 可以省去把向量转成 Python 列表的序列化开销。

## 测试环境与原始数据

| 平台 | 硬件与软件环境 | 测试内容 |
|---|---|---|
| NVIDIA RTX Spark (GB10) | ARM64 (`aarch64`), CUDA 13.0, `torch 2.14.1+cu130` | 主 CUDA 基准机（4,096 条中英混合文本，中位 95 字符，p90 206 字符） |
| 第二台 RTX Spark | ARM64 (`aarch64`), CUDA 13.2, `torch 2.16.0+cu132` | 全新 WSL2 跨机复现（1,024 条文本） |
| 笔记本 x86_64 GPU | RTX 3080 Laptop 16 GB, WSL2, `torch 2.14.0+cu130`, `vllm 0.36.0`, `sglang 1.0.1` | 与 vLLM / SGLang 同机对比（权重从内存盘 `/dev/shm` 加载） |
| AMD Radeon 8060S | RDNA 3.5, ROCm `torch 2.9.1+rocm7.13.0` | 非 CUDA / 无 `varlen_attn` 回退与 AOTriton 验证 |
| CPU 平台 | ARM64 Spark CPU, AMD x86_64 集群 CPU, Intel x86_64 笔记本 CPU | ONNX Runtime FP32 / INT8 对比（`onnxruntime 1.32.0`） |

原始结果 JSON 全部归档在 [`benchmarks/results/`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results)：

- [`rtx-spark-1-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx-spark-1-1227.json)：GB10 4,096 条消融、HF/ST/TEI 基线、`orjson` HTTP、重排、多模态与精度核验。
- [`rtx-spark-2-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx-spark-2-1227.json)：第二台 RTX Spark 复现数据。
- [`rtx3080-vllm-sglang-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx3080-vllm-sglang-1227.json)：RTX 3080 x86_64 上 HF / vLLM / SGLang / VJet 对比。
- [`rocm-1227/amd_4096_results.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rocm-1227/amd_4096_results.json) 与 [`rocm-1227/amd_rerank_bge_colbert_rocm_1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rocm-1227/amd_rerank_bge_colbert_rocm_1227.json)：AMD ROCm 吞吐、重排与 ColBERT 核验。
- [`onnx-1227/onnx_vs_fastembed_x86_1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/onnx-1227/onnx_vs_fastembed_x86_1227.json)：ONNX 与 FastEmbed x86_64 CPU 对比。

### Qwen3-Embedding-0.6B（`last` 池化，fp16，`max_length=1024`，4,096 条，GB10）

| 后端 | 模式 | 批量吞吐 | 在线 n=1 (ms) | 在线 n=32 (ms) | 在线 n=256 (ms) | 峰值显存 (MB) | `min_cos_vs_hf` |
|---|---|---:|---:|---:|---:|---:|---:|
| HF Transformers (`sdpa`, 未排序, `bs=64`) | 进程内 | 61.4 texts/s | 45.4 | 816.0 | 9,100.0 | 10,129 | 0.9999942 |
| HF Transformers (`sdpa`, 长度排序, `bs=64`) | 进程内 | 214.9 texts/s | 33.3 | 810.7 | 4,080.3 | 10,066 | 0.9999927 |
| Sentence-Transformers 6.3.0 (`lasttoken`, text 模态, `bs=64`) | 进程内 | 216.2 texts/s | 38.0 | 795.9 | 4,012.8 | 3,026 | 0.9999921 |
| VJet (`use_packed=False`, `bs=64`) | 进程内 | 60.8 texts/s | 47.9 | 812.7 | 9,122.2 | 10,130 | 0.9999921 |
| VJet (`packed`, 无 Triton 融合, `mt=8192`) | 进程内 | 329.9 texts/s | 47.4 | 114.1 | 899.4 | 1,541 | 0.9999939 |
| **VJet (`packed` + Triton 融合, `mt=8192`)** | **进程内** | **731.7 texts/s** | **13.1** | **59.5** | **410.3** | **1,557** | **0.9999934** |
| VJet (`packed` + Triton 融合, `mt=16384`) | 进程内 | 736.9 texts/s | 12.7 | 58.4 | 406.4 | 1,947 | 0.9999934 |
| VJet (`packed` + Triton 融合, `mt=32768`) | 进程内 | 742.2 texts/s | 14.4 | 61.9 | 401.7 | 2,723 | 0.9999934 |
| 本地 TEI v1.10.1 (`--max-batch-tokens 8192`) | HTTP `/embed` | 395.1 texts/s | 25.2 | 139.1 | 763.8 | - | 0.9999926 |
| 本地 TEI v1.10.1 (`--max-batch-tokens 32768`) | HTTP `/embed` | 390.6 texts/s | 27.1 | 139.5 | 786.2 | - | 0.9999926 |
| VJet (`server`, 标准库 `json`) | HTTP `/embed` | 545.1 texts/s | 16.0 | 76.2 | 527.3 | - | 0.9999934 |
| **VJet (`server`, `orjson` + `return_tensors="np"`)** | **HTTP `/embed`** | **661.0 texts/s** | **13.7** | **63.4** | **432.4** | - | **0.9999934** |

- **HTTP 对比 TEI**：开启 `orjson` 后为 **661.0 vs 395.1 texts/s（+67.3%）**，用标准库 `json` 也有 545.1 texts/s（+38.0%）；n=32 延迟降低 **54.4%**（63.4 vs 139.1 ms），n=256 降低 **43.4%**。
- **消融数据**：单独开启 packed `varlen_attn` 就从 60.8 提升到 329.9 texts/s；加上融合 Triton 算子后达到 731.7 texts/s（比 HF 排序快 **3.4x**，峰值显存降 **84.5%**：1,557 vs 10,066 MB）。
- 关于 ST 6.3.0：该权重缺少 `1_Pooling/config.json`，ST 6.3 会因 chat template 自动识别成 `message` 模态导致向量偏移；实测中固定了 `text` 模态并显式设置 `Pooling(pooling_mode="lasttoken")`，与 HF 对齐（`min_cos=0.9999921`）。

### BAAI/bge-m3（`cls` 池化，fp16，`max_length=1024`，4,096 条，GB10）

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

- **进程内 packed 对比 ST 6.3.0**：**1,058.3 vs 703.5 texts/s（+50.4%）**，峰值显存低 **43.7%**（1,342 vs 2,385 MB）。
- **HTTP 对比 TEI**：**952.8 vs 699.3 texts/s（比 `mt=8192` 快 +36.3%，比 `mt=32768` 快 +30.4%）**。
- **单次前向三路混合**：一次前向同时算完稠密、稀疏和 ColBERT；使用 `return_tensors="np"` 比 Python float 列表快 **2.22x**（365.5 vs 164.7 texts/s）。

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

### RTX 3080 Laptop 16 GB（`x86_64` WSL2）：HF vs vLLM 0.36.0 vs SGLang 1.0.1 vs VJet

权重从内存盘（`/dev/shm`）加载，逐个串行，4,096 条文本，`fp16`，`max_length=1024`：

| 模型 | 后端 | 批量吞吐 | 在线 n=1 / 32 / 256 (ms) | 冷启动 | GPU 显存 | `min_cos_vs_hf` |
|---|---|---:|---|---:|---:|---:|
| `bge-m3` | HF Transformers（排序） | 407.5 texts/s | 15.9 / 350.8 / 1,511.1 | 7.65 s | 7,282 MB (torch 2,401) | 0.9999999 |
| `bge-m3` | vLLM 0.36.0 (`runner="pooling"`) | 510.6 texts/s | **10.1** / 88.2 / 539.2 | 45.61 s | 4,991 MB | 0.9999521 |
| `bge-m3` | SGLang 1.0.1 (`triton`, 关 radix cache) | 失败（`roberta.py:94` `AssertionError`） | - | - | - | - |
| `bge-m3` | **VJet (packed)** | **551.5 texts/s (+8.0% vs vLLM)** | 23.7 / **75.8** / **490.4** | **7.67 s（快约 6 倍）** | **4,896 MB (torch 1,316)** | **0.9999750** |
| `Qwen3-Embedding-0.6B` | HF Transformers（排序） | 70.7 texts/s | 44.0 / - / 9,897.6 | 9.24 s | 15,348 MB (torch 10,079) | 0.9999998 |
| `Qwen3-Embedding-0.6B` | SGLang 1.0.1 (`triton`, `disable_radix_cache=True`) | 368.4 texts/s | 18.8 / 121.6 / 834.1 | 45.68 s | 12,944 MB | 0.9999848 |
| `Qwen3-Embedding-0.6B` | vLLM 0.36.0 (`runner="pooling"`) | **379.3 texts/s** | 13.2\* / 63.9\* / 345.1\* | 49.89 s | 15,127 MB | 0.9999895 |
| `Qwen3-Embedding-0.6B` | **VJet (packed + Triton)** | **370.6 - 378.9 texts/s（与 vLLM 同级，高于 SGLang）** | 27.0 / **115.8** / 837.9 | **7.64 s（快约 6.5 倍）** | **5,190 MB (torch 1,533)** | **0.9999941** |

\* vLLM 0.36.0 默认开启 `enable_prefix_caching=True`，重复的在线批次会命中 KV 前缀缓存。SGLang 关闭 radix cache（`disable_radix_cache=True`）后的在线延迟（`121.6 / 834.1 ms`）与 VJet（`115.8 / 837.9 ms`）接近。VJet 不依赖前缀缓存虚增在线成绩。

> 为什么 RTX Spark #1 上没跑 vLLM/SGLang：PyPI 没有 ARM64 + CUDA 13.0 的预编译 vLLM 包，SGLang JIT 又依赖完整的系统 CUDA Toolkit（`nvcc` + `ninja`）。因此改在 x86_64（RTX 3080 Laptop）上直接实测。RTX 3080 上 SGLang 切到 `attention_backend="triton"` 后 Qwen3 正常跑通，BGE-M3 触发内部 `roberta.py:94` 断言失败。

### NVIDIA CUDA vs AMD ROCm（同一份 4,096 条语料，`fp16`，`max_length=1024`）

在 AMD ROCm（`torch 2.9.1+rocm7.13.0`，没有 `torch.nn.attention.varlen`）上，VJet 会自动回退到按长度排序的 padded 推理。设置 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` 可在 RDNA 3.5 上开启 AOTriton 注意力优化。

| 模型 | 平台与 GPU | 执行路径 | 批量吞吐 | 在线 n=1 (ms) | 在线 n=32 (ms) | 在线 n=256 (ms) | 峰值显存 | `min_cos_vs_hf` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bge-m3` | NVIDIA RTX Spark / GB10 | Packed `varlen_attn` | 1,058.3 texts/s | 9.4 | 38.9 | 253.5 | 1,342 MB | 0.9999585 |
| `bge-m3` | AMD Radeon 8060S (ROCm + AOTriton) | 按长度排序 padded | 330.5 texts/s | 7.5 | 436.6 | 1,882.7 | 2,524 MB | 0.9999418 |
| `Qwen3-Embedding-0.6B` | NVIDIA RTX Spark / GB10 | Packed `varlen_attn` + Triton | 731.7 texts/s | 13.1 | 59.5 | 410.3 | 1,557 MB | 0.9999934 |
| `Qwen3-Embedding-0.6B` | AMD Radeon 8060S (ROCm + AOTriton) | 按长度排序 padded | 124.9 texts/s | 18.8 | 1,448.0 | 6,965.5 | 10,362 MB | 0.9999893 |

补充 ROCm 精度验证：`bge-reranker-v2-m3` logits 余弦 `1.0`、`max_abs_diff = 0.0`，吞吐 **284.3 docs/s**（`bs=64`，512 条文档）；BGE-M3 ColBERT MaxSim 在全部样例查询上自检索 Top-1 命中。

### Qwen2 `PackedAdapter` 加速比（256 条变长文本，fp16，`max_length=1024`，GB10）

| 模型 | Padded (ms) | Packed `varlen_attn` (ms) | 加速比 | `min_cos_vs_padded` |
|---|---:|---:|---:|---:|
| `BAAI/bge-code-v1` (Qwen2 1.5B) | 3,183.5 | **1,292.4** | **2.46x** | 0.9999923 |
| `jinaai/jina-code-embeddings-0.5b` (Qwen2 0.5B) | 1,349.7 | **518.8** | **2.60x** | 0.9999321 |

### 纯 CPU ONNX Runtime 后端（`ort 1.32.0`）

在 `bge-small-zh-v1.5`（512 条）和 `bge-reranker-v2-m3`（64 条文档）上测得，配置为 `enable_mem_pattern=False`、物理核 `intra_op_num_threads` 和 `max_batch_tokens` 预算切分：

| 平台 | 模型 | 变体 | 体积 | 吞吐 | 与 PyTorch FP32 精度对比 |
|---|---|---|---:|---:|---|
| ARM64 Spark CPU | `bge-small-zh-v1.5` | ONNX FP32 | 90.4 MB | **303.7 texts/s** | `min_cos=0.9999999` |
| ARM64 Spark CPU | `bge-small-zh-v1.5` | ONNX INT8 | 22.8 MB (-75%) | **605.9 texts/s** | `min_cos=0.9427` |
| ARM64 Spark CPU | `bge-reranker-v2-m3` | ONNX FP32 / INT8 | ~2.1 GB / 543.3 MB | **7.7 / 23.8 docs/s** | `max_diff=1.3e-5` / `0.783` |
| AMD x86_64 集群 CPU | `bge-small-zh-v1.5` | ONNX FP32 / INT8 | 90.5 / 22.8 MB | **506.1 / 662.8 texts/s** | `0.9999999` / `0.9411` |
| x86_64 笔记本 CPU (WSL2, 5900HX) | `bge-small-zh-v1.5` | **VJet ONNX FP32 / INT8** | 90.5 / 22.8 MB | **92.0 / 132.2 texts/s** | **与 FastEmbed 1.0** (FP32) |
| x86_64 笔记本 CPU (WSL2, 5900HX) | `bge-small-zh-v1.5` | Qdrant FastEmbed 0.10.0 | 90.5 / 22.8 MB | 84.9 / 153.0 texts/s | 参考基准 |

启用上述优化后，VJet ONNX FP32 从 53.1 提到 **92.0 texts/s**（**+73.3%**，余弦 `1.0` 下比 FastEmbed FP32 快 **+8.4%**）；INT8 从 77.0 提到 **132.2 texts/s**。未做校准的动态 INT8 量化可把模型体积缩减 75%、CPU 提速 1.3x - 3.3x，但在小 BERT 上最差余弦偏移约 `0.06`；对精度要求严格（`min_cos > 0.999`）时建议优先用 FP32 ONNX。

### 跨机复现：第二台 RTX Spark（全新 WSL2）

全新 `Ubuntu 24.04` WSL2 环境（`torch 2.16.0+cu132`，`transformers 4.57.3`，权重从 HF 镜像下载），**1,024 条**混合语料，`fp16`，`max_length=1024`：

| 指标 | 同机 HF | VJet | 收益 / 精度 |
|---|---:|---:|---|
| Qwen3-0.6B 批量吞吐（HF 排序 / 未排序） | 180.1 / 121.4 texts/s | **423.8 texts/s** | **2.35x / 3.49x** |
| Qwen3-0.6B 在线 n=1 / n=32 / n=256 | 30.4 / 252.4 / 2,104.1 ms | **11.5 / 73.4 / 586.1 ms** | **快 2.6x / 3.4x / 3.6x** |
| Qwen3-0.6B `min_cos_vs_hf` | - | **0.9999970** | 峰值显存 2,724 MB |
| BGE-M3 稠密吞吐 / `min_cos_vs_hf` | - | **892.9 texts/s / 0.9999922** | 稀疏与 ColBERT 已验证 |
| `bge-reranker-v2-m3`（128 条文档，`bs=64`） | `cos=1.0`, `max_abs_diff=0.0` | 1,370.6 docs/s | logits 完全一致 |
