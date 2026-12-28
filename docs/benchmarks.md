# Benchmarks

All numbers below are measured on real hardware, strictly serially (one backend process/server at a time on the GPU), reporting **worst-case cosine similarity (`min_cos_vs_hf`)** against a Hugging Face fp16 reference on the same machine, never just averages.

![VJet throughput, cold start and VRAM comparison](/benchmark-overview.svg)

## Rules for fair comparison

1. **One backend at a time** on a single GPU: concurrent servers contend for compute, memory bandwidth and activation memory.
2. **Separate processes per backend** to avoid `transformers` version conflicts.
3. **Report precision, `max_length`, batch/token budget and `min_cos_vs_hf`** together with `texts/s`.
4. **Label in-process vs HTTP throughput**: HTTP numbers include JSON parse/serialize and HTTP framing. Optional `orjson` (`pip install "vjet[http]"`) with `return_tensors="np"` removes Python float-list overhead from the response path.

## Hardware & raw data

| Platform | Chip / arch | Role |
|---|---|---|
| NVIDIA RTX Spark (GB10) | ARM64 (`aarch64`), CUDA 13.0, `torch 2.14.1+cu130` | Main CUDA benchmark host (4096-text mixed CN/EN corpus, median 95 chars, p90 206 chars) |
| Second RTX Spark | ARM64 (`aarch64`), CUDA 13.2, `torch 2.16.0+cu132` | Fresh WSL2 cross-machine reproduction (1024-text corpus) |
| Laptop x86_64 GPU | RTX 3080 Laptop 16 GB, WSL2, `torch 2.14.0+cu130`, `vllm 0.36.0`, `sglang 1.0.1` | Head-to-head vs vLLM / SGLang (weights read from RAM disk `/dev/shm`) |
| AMD Radeon 8060S | RDNA 3.5, ROCm `torch 2.9.1+rocm7.13.0` | Non-CUDA / `varlen_attn`-absent fallback & AOTriton verification |
| CPUs | ARM64 Spark CPU, AMD x86_64 cluster CPU, Intel x86_64 laptop CPU | ONNX Runtime FP32 / INT8 tests (`onnxruntime 1.32.0`) |

Archived raw result JSONs in [`benchmarks/results/`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results):

- [`rtx-spark-1-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx-spark-1-1227.json) — GB10 4,096-text ablation, HF/ST/TEI baselines, `orjson` HTTP runs, rerank, multimodal and model parity.
- [`rtx-spark-2-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx-spark-2-1227.json) — second RTX Spark reproduction run.
- [`rtx3080-vllm-sglang-1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rtx3080-vllm-sglang-1227.json) — RTX 3080 x86_64 HF / vLLM / SGLang / VJet runs.
- [`rocm-1227/amd_4096_results.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rocm-1227/amd_4096_results.json) and [`rocm-1227/amd_rerank_bge_colbert_rocm_1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/rocm-1227/amd_rerank_bge_colbert_rocm_1227.json) — AMD ROCm throughput, rerank and ColBERT checks.
- [`onnx-1227/onnx_vs_fastembed_x86_1227.json`](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/results/onnx-1227/onnx_vs_fastembed_x86_1227.json) — ONNX vs FastEmbed x86_64 CPU comparison.

### Qwen3-Embedding-0.6B (`last` pooling, fp16, `max_length=1024`, 4,096 texts, GB10)

| Backend | Mode | Bulk throughput | Online n=1 (ms) | Online n=32 (ms) | Online n=256 (ms) | Peak VRAM (MB) | `min_cos_vs_hf` |
|---|---|---:|---:|---:|---:|---:|---:|
| HF Transformers (`sdpa`, unsorted, `bs=64`) | In-process | 61.4 texts/s | 45.4 | 816.0 | 9,100.0 | 10,129 | 0.9999942 |
| HF Transformers (`sdpa`, length-sorted, `bs=64`) | In-process | 214.9 texts/s | 33.3 | 810.7 | 4,080.3 | 10,066 | 0.9999927 |
| Sentence-Transformers 6.3.0 (`lasttoken`, text modality, `bs=64`) | In-process | 216.2 texts/s | 38.0 | 795.9 | 4,012.8 | 3,026 | 0.9999921 |
| VJet (`use_packed=False`, `bs=64`) | In-process | 60.8 texts/s | 47.9 | 812.7 | 9,122.2 | 10,130 | 0.9999921 |
| VJet (`packed`, no Triton fusion, `mt=8192`) | In-process | 329.9 texts/s | 47.4 | 114.1 | 899.4 | 1,541 | 0.9999939 |
| **VJet (`packed` + Triton fused, `mt=8192`)** | **In-process** | **731.7 texts/s** | **13.1** | **59.5** | **410.3** | **1,557** | **0.9999934** |
| VJet (`packed` + Triton fused, `mt=16384`) | In-process | 736.9 texts/s | 12.7 | 58.4 | 406.4 | 1,947 | 0.9999934 |
| VJet (`packed` + Triton fused, `mt=32768`) | In-process | 742.2 texts/s | 14.4 | 61.9 | 401.7 | 2,723 | 0.9999934 |
| Local TEI v1.10.1 (`--max-batch-tokens 8192`) | HTTP `/embed` | 395.1 texts/s | 25.2 | 139.1 | 763.8 | — | 0.9999926 |
| Local TEI v1.10.1 (`--max-batch-tokens 32768`) | HTTP `/embed` | 390.6 texts/s | 27.1 | 139.5 | 786.2 | — | 0.9999926 |
| VJet (`server`, stdlib `json`) | HTTP `/embed` | 545.1 texts/s | 16.0 | 76.2 | 527.3 | — | 0.9999934 |
| **VJet (`server`, `orjson` + `return_tensors="np"`)** | **HTTP `/embed`** | **661.0 texts/s** | **13.7** | **63.4** | **432.4** | — | **0.9999934** |

- **HTTP vs TEI**: **661.0 vs 395.1 texts/s (+67.3%)** with `orjson` (545.1 texts/s, +38.0% with stdlib `json`), n=32 latency down **54.4%** (63.4 vs 139.1 ms), n=256 down **43.4%**.
- **Ablation**: packed `varlen_attn` alone lifts 60.8 → 329.9 texts/s; adding fused Triton kernels lifts it to 731.7 texts/s (**3.4x** over HF sorted, with **84.5% less** peak VRAM: 1,557 vs 10,066 MB).
- Note on ST 6.3.0: the checkpoint's `1_Pooling/config.json` was absent and ST 6.3's chat-template auto-modality picks `message` (changing embeddings); the measured ST row pins plain `text` modality and explicit `Pooling(pooling_mode="lasttoken")`, verified against HF (`min_cos=0.9999921`).

### BAAI/bge-m3 (`cls` pooling, fp16, `max_length=1024`, 4,096 texts, GB10)

| Backend | Mode | Bulk throughput | Online n=1 (ms) | Online n=32 (ms) | Online n=256 (ms) | Peak VRAM (MB) | `min_cos_vs_hf` |
|---|---|---:|---:|---:|---:|---:|---:|
| HF Transformers (`sdpa`, unsorted, `bs=64`) | In-process | 223.0 texts/s | 7.4 | 191.1 | 1,678.5 | 2,467 | 0.9999999 |
| HF Transformers (`sdpa`, length-sorted, `bs=64`) | In-process | 707.1 texts/s | 8.5 | 189.4 | 797.5 | 2,433 | 0.9999999 |
| Sentence-Transformers 6.3.0 (`sdpa`, `bs=64`) | In-process | 703.5 texts/s | 9.9 | 190.5 | 793.6 | 2,385 | 0.9999999 |
| VJet (`use_packed=False`, `bs=64`) | In-process | 221.5 texts/s | 9.4 | 189.6 | 1,678.4 | 2,470 | 0.9999999 |
| **VJet (`packed`, `mt=8192`)** | **In-process** | **1,058.3 texts/s** | **9.4** | **38.9** | **253.5** | **1,342** | **0.9999585** |
| VJet (`encode_hybrid` 3-way, Python list) | In-process | 164.7 texts/s | 14.4 | 203.4 | 1,463.2 | 1,512 | 0.9999585 |
| **VJet (`encode_hybrid` 3-way, `return_tensors="np"`)** | **In-process** | **365.5 texts/s** | **11.6** | **102.6** | **728.1** | **1,513** | **0.9999585** |
| Local TEI v1.10.1 (`--max-batch-tokens 8192`) | HTTP `/embed` | 699.3 texts/s | 17.0 | 79.7 | 356.8 | — | 0.9998694 |
| Local TEI v1.10.1 (`--max-batch-tokens 32768`) | HTTP `/embed` | 730.4 texts/s | 16.9 | 81.9 | 346.9 | — | 0.9998694 |
| VJet (`server`, stdlib `json`) | HTTP `/embed` | 720.8 texts/s | 10.6 | 55.7 | 362.9 | — | 0.9999585 |
| **VJet (`server`, `orjson` + `return_tensors="np"`)** | **HTTP `/embed`** | **952.8 texts/s** | **10.7** | **42.8** | **272.1** | — | **0.9999585** |

- **In-process packed vs ST 6.3.0**: **1,058.3 vs 703.5 texts/s (+50.4%)**, **43.7% lower** peak VRAM (1,342 vs 2,385 MB).
- **HTTP vs TEI**: **952.8 vs 699.3 texts/s (+36.3% over `mt=8192`, +30.4% over `mt=32768`)**.
- **One-pass 3-way hybrid**: dense + sparse + ColBERT in one forward pass; `return_tensors="np"` gives **2.22x** over Python float lists (365.5 vs 164.7 texts/s).

### Cross-encoder reranking (`bge-reranker-v2-m3`, fp16, `max_length=512`, 128 docs, `bs=32`)

| Mode | Median latency | Throughput | Peak VRAM | `max_abs_diff` |
|---|---:|---:|---:|---:|
| `CrossEncoderReranker` (`sort_by_length=False`) | 477.8 ms | 267.9 docs/s | 1,444 MB | 0.0 (ref) |
| **`CrossEncoderReranker` (`sort_by_length=True`, default)** | **309.2 ms** | **413.9 docs/s (+54.5%)** | **1,444 MB** | **0.0** |

### Multimodal (`jinaai/jina-embeddings-v4`, bf16, GB10)

| Task | Batch / count | Median latency | Throughput | Peak VRAM | Parity vs official |
|---|---|---:|---:|---:|---:|
| Text single-vector (2048-d) | 32 texts (`bs=16`) | 3,552.9 ms | 9.01 texts/s | 11,560 MB | `0.99999994` |
| Text multi-vector (128-d/token) | 32 texts (`bs=16`) | 3,576.2 ms | 8.95 texts/s | 11,560 MB | exact match |
| Image single-vector (512x512, 2048-d) | 8 images (`bs=4`) | 3,481.9 ms | 2.30 imgs/s | 8,656 MB | `1.0` |
| Image multi-vector (512x512, 128-d/token) | 8 images (`bs=4`) | 3,807.0 ms | 2.10 imgs/s | 8,656 MB | exact match |

### RTX 3080 Laptop 16 GB (`x86_64` WSL2): HF vs vLLM 0.36.0 vs SGLang 1.0.1 vs VJet

Weights loaded from RAM (`/dev/shm`), strictly serial runs, 4,096 texts, `fp16`, `max_length=1024`:

| Model | Backend | Bulk throughput | Online n=1 / 32 / 256 (ms) | Cold start | GPU VRAM used | `min_cos_vs_hf` |
|---|---|---:|---|---:|---:|---:|
| `bge-m3` | HF Transformers (sorted) | 407.5 texts/s | 15.9 / 350.8 / 1,511.1 | 7.65 s | 7,282 MB (torch 2,401) | 0.9999999 |
| `bge-m3` | vLLM 0.36.0 (`runner="pooling"`) | 510.6 texts/s | **10.1** / 88.2 / 539.2 | 45.61 s | 4,991 MB | 0.9999521 |
| `bge-m3` | SGLang 1.0.1 (`triton`, no radix cache) | failed (`roberta.py:94` `AssertionError`) | — | — | — | — |
| `bge-m3` | **VJet (packed)** | **551.5 texts/s (+8.0% vs vLLM)** | 23.7 / **75.8** / **490.4** | **7.67 s (~6x faster)** | **4,896 MB (torch 1,316)** | **0.9999750** |
| `Qwen3-Embedding-0.6B` | HF Transformers (sorted) | 70.7 texts/s | 44.0 / — / 9,897.6 | 9.24 s | 15,348 MB (torch 10,079) | 0.9999998 |
| `Qwen3-Embedding-0.6B` | SGLang 1.0.1 (`triton`, `disable_radix_cache=True`) | 368.4 texts/s | 18.8 / 121.6 / 834.1 | 45.68 s | 12,944 MB | 0.9999848 |
| `Qwen3-Embedding-0.6B` | vLLM 0.36.0 (`runner="pooling"`) | **379.3 texts/s** | 13.2\* / 63.9\* / 345.1\* | 49.89 s | 15,127 MB | 0.9999895 |
| `Qwen3-Embedding-0.6B` | **VJet (packed + Triton)** | **370.6–378.9 texts/s (parity w/ vLLM, beats SGLang)** | 27.0 / **115.8** / 837.9 | **7.64 s (~6.5x faster)** | **5,190 MB (torch 1,533)** | **0.9999941** |

\* vLLM 0.36.0 defaults to `enable_prefix_caching=True`, so repeated identical online batches hit KV prefix cache. With radix cache disabled (`disable_radix_cache=True`), SGLang online latencies (`121.6 / 834.1 ms`) match VJet (`115.8 / 837.9 ms`) — VJet does not use prefix caching tricks to inflate online scores.

> Why no vLLM/SGLang on RTX Spark #1: PyPI has no prebuilt `cp312-aarch64` vLLM wheel for ARM64 + CUDA 13.0, and SGLang's JIT requires system `nvcc` + `ninja` (full CUDA Toolkit). On x86_64 (`RTX 3080 Laptop`) both were installed and tested directly. On RTX 3080 SGLang also required CUDA Toolkit for Triton path; once run with `attention_backend="triton"`, Qwen3 worked and BGE-M3 hit an internal `roberta.py:94` assertion.

### NVIDIA CUDA vs AMD ROCm (same 4,096-text corpus, `fp16`, `max_length=1024`)

On AMD ROCm (`torch 2.9.1+rocm7.13.0`, where `torch.nn.attention.varlen` is absent), VJet automatically falls back to length-sorted padded inference. Set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` to enable AOTriton efficient attention on RDNA 3.5.

| Model | Platform & GPU | Execution path | Bulk throughput | Online n=1 (ms) | Online n=32 (ms) | Online n=256 (ms) | Peak VRAM | `min_cos_vs_hf` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bge-m3` | NVIDIA RTX Spark / GB10 | Packed `varlen_attn` | 1,058.3 texts/s | 9.4 | 38.9 | 253.5 | 1,342 MB | 0.9999585 |
| `bge-m3` | AMD Radeon 8060S (ROCm + AOTriton) | Length-sorted padded | 330.5 texts/s | 7.5 | 436.6 | 1,882.7 | 2,524 MB | 0.9999418 |
| `Qwen3-Embedding-0.6B` | NVIDIA RTX Spark / GB10 | Packed `varlen_attn` + Triton | 731.7 texts/s | 13.1 | 59.5 | 410.3 | 1,557 MB | 0.9999934 |
| `Qwen3-Embedding-0.6B` | AMD Radeon 8060S (ROCm + AOTriton) | Length-sorted padded | 124.9 texts/s | 18.8 | 1,448.0 | 6,965.5 | 10,362 MB | 0.9999893 |

Additional ROCm parity checks: `bge-reranker-v2-m3` logits cosine `1.0`, `max_abs_diff = 0.0` at **284.3 docs/s** (`bs=64`, 512 docs); BGE-M3 ColBERT MaxSim self-retrieval Top-1 on all sample queries.

### Qwen2 `PackedAdapter` speedup (256 mixed-length texts, fp16, `max_length=1024`, GB10)

| Model | Padded (ms) | Packed `varlen_attn` (ms) | Speedup | `min_cos_vs_padded` |
|---|---:|---:|---:|---:|
| `BAAI/bge-code-v1` (Qwen2 1.5B) | 3,183.5 | **1,292.4** | **2.46x** | 0.9999923 |
| `jinaai/jina-code-embeddings-0.5b` (Qwen2 0.5B) | 1,349.7 | **518.8** | **2.60x** | 0.9999321 |

### Lightweight ONNX Runtime backend (CPU, `ort 1.32.0`)

Measured on `bge-small-zh-v1.5` (512 texts) and `bge-reranker-v2-m3` (64 docs), with `enable_mem_pattern=False`, physical-core `intra_op_num_threads` and `max_batch_tokens` budgeting:

| Platform | Model | Variant | Size | Throughput | Parity vs PyTorch FP32 |
|---|---|---|---:|---:|---|
| ARM64 Spark CPU | `bge-small-zh-v1.5` | ONNX FP32 | 90.4 MB | **303.7 texts/s** | `min_cos=0.9999999` |
| ARM64 Spark CPU | `bge-small-zh-v1.5` | ONNX INT8 | 22.8 MB (-75%) | **605.9 texts/s** | `min_cos=0.9427` |
| ARM64 Spark CPU | `bge-reranker-v2-m3` | ONNX FP32 / INT8 | ~2.1 GB / 543.3 MB | **7.7 / 23.8 docs/s** | `max_diff=1.3e-5` / `0.783` |
| AMD x86_64 cluster CPU | `bge-small-zh-v1.5` | ONNX FP32 / INT8 | 90.5 / 22.8 MB | **506.1 / 662.8 texts/s** | `0.9999999` / `0.9411` |
| x86_64 laptop CPU (WSL2, 5900HX) | `bge-small-zh-v1.5` | **VJet ONNX FP32 / INT8** | 90.5 / 22.8 MB | **92.0 / 132.2 texts/s** | **1.0 vs FastEmbed** (FP32) |
| x86_64 laptop CPU (WSL2, 5900HX) | `bge-small-zh-v1.5` | Qdrant FastEmbed 0.10.0 | 90.5 / 22.8 MB | 84.9 / 153.0 texts/s | reference |

With these settings VJet ONNX FP32 improved from 53.1 to **92.0 texts/s** (**+73.3%**, beating FastEmbed FP32 by **+8.4%** at cosine `1.0`); INT8 improved from 77.0 to **132.2 texts/s**. Uncalibrated dynamic INT8 shrinks size by 75% and speeds up CPU 1.3x–3.3x, with worst-case cosine drift around `0.06` on small BERT — prefer FP32 ONNX when strict `min_cos > 0.999` parity matters.

### Cross-machine reproduction: second RTX Spark (fresh WSL2)

Fresh `Ubuntu 24.04` WSL2 environment (`torch 2.16.0+cu132`, `transformers 4.57.3`, weights downloaded from HF mirror), **1,024-text** mixed corpus, `fp16`, `max_length=1024`:

| Metric | HF (same machine) | VJet | Gain / parity |
|---|---:|---:|---|
| Qwen3-0.6B bulk throughput (HF sorted / unsorted) | 180.1 / 121.4 texts/s | **423.8 texts/s** | **2.35x / 3.49x** |
| Qwen3-0.6B online n=1 / n=32 / n=256 | 30.4 / 252.4 / 2,104.1 ms | **11.5 / 73.4 / 586.1 ms** | **2.6x / 3.4x / 3.6x faster** |
| Qwen3-0.6B `min_cos_vs_hf` | — | **0.9999970** | Peak VRAM 2,724 MB |
| BGE-M3 dense throughput / `min_cos_vs_hf` | — | **892.9 texts/s / 0.9999922** | Sparse & ColBERT verified |
| `bge-reranker-v2-m3` (128 docs, `bs=64`) | `cos=1.0`, `max_abs_diff=0.0` | 1,370.6 docs/s | Exact logits |
