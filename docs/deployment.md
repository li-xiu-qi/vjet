# Deployment, Tuning & Troubleshooting

Practical guidance for picking the right backend, tuning throughput, running in offline or mirrored environments, and diagnosing common errors.

## 1. Choosing hardware and backend

| Environment | Recommended backend | Install extra | Key behavior |
|---|---|---|---|
| NVIDIA CUDA GPU | `EmbeddingEngine` / `CrossEncoderReranker` (`--backend torch`) | `.[torch,kernels,http]` | Uses packed `varlen_attn` + fused Triton kernels on supported families (`qwen3`, `qwen2`, CLS `xlm-roberta`), falls back to length-sorted padded on others |
| AMD ROCm GPU | `EmbeddingEngine` / `CrossEncoderReranker` (`--backend torch`) | `.[torch,http]` | Automatically falls back to length-sorted padded when `torch.nn.attention.varlen` is absent. Set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` on RDNA 3.5 for AOTriton efficient attention |
| CPU / edge / DirectML | `OnnxEmbeddingEngine` / `OnnxReranker` (`--backend onnx`) | `.[onnx,http]` | Zero PyTorch or `transformers` runtime when `tokenizer.json` is present; fastest lightweight CPU deployment |

## 2. Performance tuning checklist

### PyTorch CUDA (`EmbeddingEngine`)
- **Keep `use_packed=True` (default)** on variable-length batches. On `Qwen3-Embedding-0.6B`, packed execution + Triton fusion delivers **3.4x** throughput and **84.5% less** peak VRAM vs length-sorted Hugging Face.
- **Tune `max_tokens` (default `8192`)**: raising `max_tokens` to `16384` or `32768` gives modest bulk throughput gains (~1% on GB10) at higher peak VRAM (`1.5 GB -> 2.7 GB`). Keep `8192` unless profiling shows kernel launch overhead dominating.
- **Return NumPy arrays (`return_tensors="np"`)**: avoids converting dense/ColBERT float matrices into nested Python lists. On 3-way `encode_hybrid`, `return_tensors="np"` is **2.22x faster** than returning Python lists.

### HTTP Server (`vjet serve`)
- **Install `orjson` (`pip install -e ".[http]"`)**: `vjet serve` serializes NumPy arrays directly without Python list round-trips. On GB10, `orjson` lifts HTTP throughput on `Qwen3-0.6B` from `545.1` to `661.0 texts/s` (+21%) and on `bge-m3` from `720.8` to `952.8 texts/s` (+32%).
- **Set `--max-queue`** (default `128`, `0` disables): caps concurrent in-flight POST requests so overloaded servers return `429 rate_limit_error` immediately instead of timing out clients.
- **Enable `--access-log` and `--api-key`** (or `VJET_API_KEY`) in production. `/health` remains unauthenticated for container liveness probes.

### ONNX Runtime CPU (`OnnxEmbeddingEngine` / `OnnxReranker`)
- **FP32 vs INT8 trade-off**: uncalibrated dynamic INT8 (`quantize_int8=True`) shrinks model size by ~75% and boosts CPU throughput 1.3x to 3.3x, but introduces worst-case cosine drift around `0.06` on small BERT models (`min_cos ~ 0.94`). Use FP32 ONNX (`onnx_path="./model_dir/model.onnx"`) whenever strict parity (`min_cos > 0.999`) matters.
- **Threads and token budget**: `OnnxEmbeddingEngine` defaults `intra_op_num_threads` to physical CPU cores, disables `enable_mem_pattern` to avoid arena spikes on variable-length batches, and slices requests by `max_batch_tokens=4096`. Override `intra_op_num_threads` only when pinning multiple worker processes on the same host.

## 3. Offline deployments and Hugging Face mirrors

- **Python classes default to `local_files_only=True`** (`EmbeddingEngine`, `CrossEncoderReranker`, `SentenceEncoder`): they never contact the network unless you pass `local_files_only=False`.
- **CLI subcommands default to `local_files_only=False`**: pass `--local-files-only` on `vjet encode`, `vjet rerank`, and `vjet serve` in air-gapped environments.
- **ONNX engines always load local directories**: export once with `export_onnx_model(...)`, then copy the whole directory (including `model.onnx.data` if the model exceeds 2 GB) to the target machine.
- **China / slow Hub networks**: set `HF_ENDPOINT=https://hf-mirror.com` before downloading weights or running `export_onnx_model` / CLI with Hub repo IDs.

## 4. Common errors and fixes

| Error / symptom | Likely cause | Fix |
|---|---|---|
| `OSError` mentioning local cache miss | `EmbeddingEngine` / `CrossEncoderReranker` defaults to `local_files_only=True` and the Hub repo ID is not cached | Pass `local_files_only=False` to download, or pass a local directory path |
| `ValueError` when passing a Hub ID to `OnnxEmbeddingEngine` / `OnnxReranker` | ONNX engines only load local directories containing `.onnx` files | Run `export_onnx_model(hub_id, "./out-onnx", local_files_only=False)` once in a `.[export]` environment, then load `./out-onnx` |
| `ModuleNotFoundError` naming an extra (`torch`, `onnx`, `multimodal`) | Optional dependency for that backend is not installed | Install the named extra, e.g. `pip install -e ".[torch]"` or `pip install -e ".[onnx]"` |
| `RuntimeError: ... reranking not available` from `EmbeddingClient.rerank` | `vjet serve` was started without `--rerank-model` | Restart `vjet serve` with `--rerank-model /path/to/reranker` |
| `ValueError` on `encode_sparse` / `encode_colbert` | Model directory lacks `sparse_linear.pt` or `colbert_linear.pt` | Use a model with those heads (e.g. `BAAI/bge-m3`) or pass `sparse_weight_path` / `colbert_weight_path` |
| `OnnxEmbeddingEngine` loads INT8 when you wanted FP32 | Auto-discovery prefers `model_quantized.onnx` and `model_int8.onnx` over `model.onnx` | Pass `onnx_path="./dir/model.onnx"` explicitly |
| Slow ROCm throughput on AMD RDNA 3.5 | Experimental AOTriton attention is not enabled | Export `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before running |
