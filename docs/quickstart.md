# Quickstart

Python **3.10+** is required. The base `vjet` package has zero mandatory dependencies (`import vjet` is lazy); install the extras for the backend you actually run.

## 1. Install

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# PyTorch text engine (dense + sparse + ColBERT + reranking)
pip install -e ".[torch]"

# Recommended: fused Qwen3 Triton kernels + HTTP orjson + ONNX CPU/DirectML support
pip install -e ".[torch,kernels,http,onnx]"
```

Optional extras defined in `pyproject.toml`:

| Extra | Packages | Purpose |
|---|---|---|
| `torch` | `torch`, `transformers`, `huggingface-hub`, `numpy` | `EmbeddingEngine`, `CrossEncoderReranker` |
| `kernels` | `triton` | Fused RMSNorm / rotary / SwiGLU on CUDA (and Triton JIT for SGLang-like kernels) |
| `multimodal` | `pillow`, `peft` | `MultiModalEncoder` (`jina-embeddings-v4` task LoRA switching) |
| `http` | `orjson` | Direct NumPy-to-JSON HTTP serialization |
| `onnx` | `onnxruntime`, `tokenizers`, `numpy` | Zero-PyTorch ONNX embedding & reranker engines (uses Rust `tokenizers` without `transformers` when `tokenizer.json` is present) |
| `export` | `torch`, `transformers`, `onnx`, `onnxruntime` | Exporting HF checkpoints to ONNX via `export_onnx_model` |

> On ROCm or a specific CUDA version, install the matching `torch` wheel from pytorch.org **before** `pip install -e ".[torch]"`. On CUDA 12/13 with `triton` bundled inside `torch`, you often do not need the `kernels` extra separately.

## 2. Choose an entry point

All primary classes are importable from top-level `vjet` (`from vjet import ...`). They are not interchangeable:

| What you want to do | Class to use | Required extra | Default `device` |
|---|---|---|---|
| Text embeddings (dense, sparse, ColBERT) | `EmbeddingEngine` | `[torch]` | `cuda` (pass `device="cpu"` on CPU) |
| Text embeddings without PyTorch (CPU/DirectML/ONNX GPU) | `OnnxEmbeddingEngine` | `[onnx]` | `auto` |
| Rerank passages for a query (logits or Qwen3 Yes/No) | `CrossEncoderReranker` | `[torch]` | `cuda` (pass `device="cpu"` on CPU) |
| Rerank with ONNX Runtime (no PyTorch runtime) | `OnnxReranker` | `[onnx]` | `auto` |
| Migrate from Sentence-Transformers (`encode` + `similarity`) | `SentenceEncoder` | `[torch]` | `cuda` (pass `device="cpu"` on CPU) |
| Text + image embeddings (`jina-embeddings-v4`) | `MultiModalEncoder` | `[torch,multimodal]` | `cuda` |
| Call a running `vjet serve` over HTTP | `EmbeddingClient` | none (stdlib) | HTTP (no local device) |

## 3. Python usage

Every engine and reranker supports `with` context management and closes automatically on exit. `close()` restores any patched Triton kernels and frees cached accelerator memory.

### Pure CPU first run (no CUDA required)

With a local model directory and `device="cpu"`:

```python
from vjet import EmbeddingEngine

with EmbeddingEngine("./bge-m3", device="cpu", local_files_only=True) as eng:
    vecs = eng.encode(["hello"])  # list[list[float]], shape (1, hidden_dim)
```

Or without PyTorch using ONNX Runtime (`pip install -e ".[onnx]"`) on a local directory containing `model.onnx` and `tokenizer.json` (export one first, see [ONNX export](#onnx-export); passing a Hub repo id here raises `ValueError` with export instructions):

```python
from vjet import OnnxEmbeddingEngine

with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["hello"], return_tensors="np")  # numpy float32 array of shape (1, dim)
```

### GPU PyTorch engine and reranker

Pass `local_files_only=False` when `model` is a Hugging Face Hub repo id that is not cached yet:

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["hello world"], query=True)          # list[list[float]]
    t = eng.encode(["hello"], return_tensors="pt")           # CPU torch.Tensor float32
    sparse = eng.encode_sparse(["hello world"], query=True)  # list[dict[int, float]]: {token_id: weight}
    multi = eng.encode_colbert(["hello world"], return_tensors="np")  # list of 2D ndarrays (tokens x dim)
    hybrid = eng.encode_hybrid(["hello"], dense=True, sparse=True, colbert=True, return_tensors="np")
    # hybrid keys: "dense" (ndarray | None), "sparse" (list[dict] | None), "colbert" (list | None)

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    scores = rr.score("what is vjet", ["vjet is a vector engine", "cooking pasta"], batch_size=16)  # list[float]
    ranked = rr.rank("what is vjet", ["doc A", "doc B"], top_k=1)
    # ranked: [{"index": int, "score": float}] sorted by score descending (ties broken by index); texts are not repeated
```

For `Qwen/Qwen3-Reranker-0.6B` (or other CausalLM `ForCausalLM` Yes/No rerankers), `CrossEncoderReranker` automatically uses left padding + left truncation, the model's official `chat_template` (passing the instruction as `system` and the input as `query` / `document` roles), and returns `P(yes)` probabilities in `[0, 1]` via `score`. For sequence-classification rerankers `score` returns raw regression logits.

### Sentence-Transformers compatible wrapper

`SentenceEncoder` wraps `EmbeddingEngine` with Sentence-Transformers parameter names (`normalize_embeddings`, `truncate_dim`, `convert_to_numpy`). It defaults to `local_files_only=True`.

```python
from vjet import SentenceEncoder

with SentenceEncoder("./bge-m3", device="cpu", local_files_only=True) as st:
    emb = st.encode(["hello", "world"], convert_to_numpy=True)  # np.ndarray float32 (2, dim)
    sim = st.similarity(emb[:1], emb[1:])                        # np.ndarray cosine similarity matrix
```

### ONNX export

Exporting requires the `[export]` extra (`pip install -e ".[export]"`); `export_onnx_model` accepts a local Hugging Face checkpoint directory (or a Hub repo id resolved via `snapshot_download`) and writes a self-contained ONNX directory. Inference afterwards only needs `[onnx]`:

```python
from vjet import OnnxEmbeddingEngine, export_onnx_model

export_onnx_model("./bge-m3", "./bge-m3-onnx", quantize_int8=True)
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["hello"], return_tensors="np")
```

What lands in the output directory:
- Always `config.json`, `tokenizer.json` (plus related tokenizer files) and `model.onnx`. For models above 2 GB, PyTorch exceeds the single-file protobuf limit, so weights are stored in **one** consolidated `model.onnx.data` sidecar next to `model.onnx` (keep the whole directory together when copying or deploying).
- With `quantize_int8=True` (shown above), `model_int8.onnx` is also written. Automatic discovery prefers quantized files (`model_quantized.onnx`, then `model_int8.onnx`) over `model.onnx`, so the example above runs the INT8 model; pass `onnx_path="./bge-m3-onnx/model.onnx"` to `OnnxEmbeddingEngine` to load FP32 explicitly.

## 4. CLI

```bash
# Encode to stdout JSON (PyTorch local dir with --local-files-only, or Hub id by default)
vjet encode --model ./bge-m3 --text "hello" --text "world" --device cpu --local-files-only

# Rank documents from the command line
vjet rerank --model ./bge-reranker-v2-m3 --query "what is vjet" \
  --doc "vjet is a vector engine" --doc "cooking pasta" --top-k 1 --device cpu --local-files-only

# Start HTTP server
vjet serve --model ./bge-m3 --host 0.0.0.0 --port 8000 \
  --rerank-model ./bge-reranker-v2-m3 --api-key "sk-my-secret"
```

CLI notes:
- `vjet encode` supports `--query`, `--sparse`, `--colbert`, `--batch-size`, `--device`, `--backend auto|torch|onnx`, `-o/--output`, and `--local-files-only`. JSON output is `{"model", "backend", "query", "sparse", "colbert", "data"}`. With `--backend onnx` (or auto-detected pure ONNX directories) it uses `OnnxEmbeddingEngine` for dense vectors and works without PyTorch; `--sparse` / `--colbert` are PyTorch-only.
- `vjet rerank` supports repeatable `--doc` or `--file` (one document per line), `--top-k`, `--device`, `--backend auto|torch|onnx`, `--batch-size`, and `-o/--output`. JSON output is `{"model", "query", "backend", "data"}` with `data` a list of `{"index", "score"}`.
- Unlike the Python classes, CLI `encode`/`rerank`/`serve` default `local_files_only` to `False` unless `--local-files-only` is passed.
- `vjet encode`, `vjet serve` and `vjet rerank` default `--backend auto`: ONNX is picked when `--model` is a local directory containing `.onnx` files and no PyTorch weights; otherwise PyTorch is used. `--device` defaults to `cuda` (`--device cpu` for CPU).
- `vjet rerank` runs only the reranker model. To serve both embeddings and reranking over HTTP, pass `--rerank-model` to `vjet serve`.

## 5. Verify a running HTTP server

After starting `vjet serve` above, send a request to confirm the service responds. With Bearer auth enabled, pass the same token in `Authorization` (or set `VJET_API_KEY`).

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Authorization: Bearer sk-my-secret" \
  -H "Content-Type: application/json" \
  -d '{"input": "hello", "model": "default"}'
```

Using the bundled stdlib client (`EmbeddingClient`):

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    health = client.health()                               # {"status": "ok", ...}
    vectors = client.encode(["hello"], openai=True)        # list[list[float]] via OpenAI /v1/embeddings
    ranked = client.rerank("what is vjet", ["doc A", "doc B"], top_k=1, return_text=True)
    # ranked: [{"index": int, "score": float, "text": str}] when return_text=True
    # client.rerank uses (query, documents, top_k=...) just like CrossEncoderReranker.rank()
```

- `EmbeddingClient` also offers `encode_sparse`, `encode_colbert`, `models`, and native TEI-format `client.encode(texts)` (pass `openai=False` default). `api_key` falls back to `VJET_API_KEY`.
- For the official OpenAI Python SDK, see [HTTP API Guide](./http-api.md#openai-python-sdk-client).

## 6. `local_files_only` defaults and error hints

- `EmbeddingEngine(...)`, `CrossEncoderReranker(...)` and `SentenceEncoder(...)` default to `local_files_only=True` and never contact Hugging Face by default. If a Hub repo id is not in the local cache, the `OSError` message reminds you to pass `local_files_only=False` or a local directory. CLI commands behave the opposite way: they default `local_files_only` to `False` unless `--local-files-only` is passed.
- `OnnxEmbeddingEngine(...)` and `OnnxReranker(...)` resolve `model` as a **local directory** only and do not download from Hugging Face. Passing a non-existent directory or Hub repo id raises `ValueError` explaining how to run `export_onnx_model` first; `local_files_only` on these classes only governs the optional `transformers` tokenizer fallback when `tokenizer.json` is missing.
- `MultiModalEncoder` defaults to `local_files_only=False` (matching `jinaai/jina-embeddings-v4` Hub loading) and `trust_remote_code=True`.
- Lazy top-level imports from `vjet` that fail on a missing optional backend (for example `torch` when only base stdlib is installed) raise `ModuleNotFoundError` naming the extra to install (such as `.[torch]`).
