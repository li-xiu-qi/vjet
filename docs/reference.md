# API & CLI Reference

Exact public signatures, CLI flags, and environment variables for VJet `0.1.0`. All primary classes are lazily exported from top-level `vjet`.

## 1. Python API

### `EmbeddingEngine`

```python
from vjet import EmbeddingEngine

EmbeddingEngine(
    model: str,
    *,
    device: str = "cuda",
    dtype: str | None = None,
    max_length: int | None = None,
    local_files_only: bool = True,
    sparse_weight_path: str | None = None,
    colbert_weight_path: str | None = None,
    use_fused_norm: bool = False,
    max_batch_size: int = 32,
    trust_remote_code: bool | None = None,
)
```

Key methods:
- `encode(texts, *, query=False, prompt=None, batch_size=None, normalize=None, output_dimension=None, use_packed=True, max_tokens=8192, return_tensors=None)` -> `list[list[float]]`, `np.ndarray` (`"np"`), or `torch.Tensor` (`"pt"`).
- `encode_sparse(texts, *, query=False, batch_size=None)` -> `list[dict[int, float]]`.
- `encode_colbert(texts, *, query=False, prompt=None, batch_size=None, normalize=True, output_dimension=None, use_packed=True, max_tokens=8192, return_tensors=None)` -> `list[Any]`.
- `encode_hybrid(texts, *, query=False, prompt=None, batch_size=None, max_tokens=8192, normalize=None, output_dimension=None, dense=True, sparse=False, colbert=False, use_packed=True, use_fused_norm=True, use_fused_rotary=True, use_fused_swiglu=True, sort_packs=False, return_tensors=None)` -> `HybridOutput` (`{"dense", "sparse", "colbert"}`).
- `count_tokens(texts)` -> `int`.
- `close()` -> releases accelerator memory and restores patched kernels.

### `CrossEncoderReranker`

```python
from vjet import CrossEncoderReranker

CrossEncoderReranker(
    model: str,
    *,
    device: str = "cuda",
    dtype: str | torch.dtype | None = None,
    max_length: int = 512,
    local_files_only: bool = True,
    trust_remote_code: bool | None = None,
)
```

Key methods:
- `score(query, documents, *, batch_size=16, sort_by_length=True, instruction=...)` -> `list[float]` (raw logits for sequence classifiers; `[0, 1]` `P(yes)` probability for CausalLM Yes/No rerankers).
- `rank(query, documents, *, top_k=None, batch_size=16, instruction=...)` -> `list[{"index": int, "score": float}]` sorted by `(-score, index)`.
- `close()`.

### `MultiModalEncoder`

```python
from vjet import MultiModalEncoder

MultiModalEncoder(
    model_path: str = "jinaai/jina-embeddings-v4",
    device: str = "cuda",
    dtype: str = "bfloat16",
    task: str = "retrieval",
    max_length: int = 8192,
    peft_path: str | None = None,
    local_files_only: bool = False,
)
```

Key methods:
- `encode_text(texts, *, task=None, normalize=True, truncate_dim=None, batch_size=8, multi_vector=False)`.
- `encode_images(images, *, task=None, normalize=True, truncate_dim=None, batch_size=8, multi_vector=False)`.
- `close()`.

### `OnnxEmbeddingEngine`, `OnnxReranker` & `export_onnx_model`

```python
from vjet import OnnxEmbeddingEngine, OnnxReranker, export_onnx_model

OnnxEmbeddingEngine(
    model: str,
    *,
    onnx_path: str | None = None,
    device: str = "auto",
    max_length: int | None = None,
    max_batch_size: int = 32,
    intra_op_num_threads: int | None = None,
    local_files_only: bool = True,
)

OnnxReranker(
    model: str,
    *,
    onnx_path: str | None = None,
    device: str = "auto",
    max_length: int = 512,
    intra_op_num_threads: int | None = None,
    local_files_only: bool = True,
)

export_onnx_model(
    model_dir: str,
    output_dir: str,
    *,
    task: str = "feature-extraction",
    opset: int = 17,
    quantize_int8: bool = False,
    local_files_only: bool = True,
) -> dict[str, str]
```

- `OnnxEmbeddingEngine.encode(texts, *, query=False, prompt=None, batch_size=None, max_batch_tokens=4096, normalize=None, output_dimension=None, sort_by_length=True, return_tensors=None)`.
- `OnnxReranker.score(query, documents, *, batch_size=16, sort_by_length=True)` and `rank(query, documents, *, top_k=None, batch_size=16)`.

### `SentenceEncoder` & `EmbeddingClient`

- `SentenceEncoder(model, device="cuda", max_length=None, local_files_only=True, **engine_kwargs)`:
  - `encode(sentences, prompt=None, batch_size=None, normalize_embeddings=False, truncate_dim=None, convert_to_numpy=True)`
  - `similarity(a, b)` -> `np.ndarray`
- `EmbeddingClient(base_url, *, timeout=60.0, default_model="default", api_key=None)`:
  - `encode(texts, *, query=False, normalize=None, output_dimension=None, model=None, openai=False)`
  - `encode_sparse(texts, *, query=False)` / `encode_colbert(texts, *, query=False)`
  - `rerank(query, documents, *, top_k=None, return_text=False)`
  - `health()` / `models()` / `close()`

### Scoring & registry helpers

- `vjet.sparse.sparse_dot(query, doc) -> float` and `vjet.sparse.map_token_ids(sparse_weights, vocab)`.
- `vjet.colbert.maxsim_score(query_vecs, doc_vecs) -> float` and `vjet.colbert.maxsim_scores(query_vecs_list, doc_vecs_list) -> list[list[float]]`.
- `register_profile_builder(model_type, builder)`, `list_registered_model_types()`.
- `register_packed_adapter(name, adapter)`, `resolve_packed_adapter(profile)`, `list_packed_adapters()`.

## 2. CLI Reference

### `vjet serve`

| Flag | Default | Description |
|---|---|---|
| `--model MODEL` | required | Local model directory or Hugging Face repo ID |
| `--host HOST` | `127.0.0.1` | Bind host |
| `--port PORT` | `8000` | Bind port |
| `--device DEVICE` | `cuda` | Device (`cuda`, `cpu`, `auto`, etc.) |
| `--backend {auto,torch,onnx}` | `auto` | Execution backend |
| `--rerank-model MODEL` | none | Optional reranker model for `/rerank` and `/v1/rerank` |
| `--multimodal-model MODEL` | none | Optional multimodal model for image inputs on `/embed` |
| `--colbert` | off | Load ColBERT projection head for token multi-vectors |
| `--api-key KEY` | `VJET_API_KEY` | Bearer auth key (all routes except `/health`) |
| `--cors-origins ORIGINS` | none | Comma-separated allowed CORS origins (e.g. `*`) |
| `--max-queue N` | `128` | Max concurrent in-flight POST requests before `429` (`0` disables) |
| `--access-log` | off | Emit JSON access logs to stderr |
| `--local-files-only` | off | Do not contact Hugging Face Hub |

### `vjet encode`

| Flag | Default | Description |
|---|---|---|
| `--model MODEL` | required | Local model directory or Hugging Face repo ID |
| `--text TEXT` | repeatable | Input text to encode |
| `--file FILE` | none | UTF-8 text file (one text per line) |
| `--query` | off | Apply query prefix |
| `--sparse` | off | Output sparse lexical weights (PyTorch only) |
| `--colbert` | off | Output token-level ColBERT multi-vectors (PyTorch only) |
| `--device DEVICE` | `cuda` | Execution device |
| `--backend {auto,torch,onnx}` | `auto` | Execution backend |
| `--batch-size N` | `16` | Batch size |
| `-o`, `--output FILE` | stdout | Write JSON output to file |
| `--local-files-only` | off | Do not contact Hugging Face Hub |

### `vjet rerank`

| Flag | Default | Description |
|---|---|---|
| `--model MODEL` | required | Local reranker directory or Hugging Face repo ID |
| `--query QUERY` | required | Query text |
| `--doc TEXT` | repeatable | Candidate document text |
| `--file FILE` | none | UTF-8 file with one document per line |
| `--top-k N` | all | Keep only top K results |
| `--device DEVICE` | `cuda` | Execution device |
| `--backend {auto,torch,onnx}` | `auto` | Execution backend |
| `--batch-size N` | `16` | Batch size |
| `-o`, `--output FILE` | stdout | Write JSON output to file |
| `--local-files-only` | off | Do not contact Hugging Face Hub |

### `vjet bench`

| Flag | Default | Description |
|---|---|---|
| `--model MODEL` | required | Local model directory or Hugging Face repo ID |
| `--device DEVICE` | `cuda` | Execution device (`cuda`, `cpu`, `auto`) |
| `--backend {auto,torch,onnx}` | `auto` | Execution backend |
| `--num-texts N` | `128` | Number of synthetic variable-length texts |
| `--batch-size N` | `32` | Batch size |
| `--max-length N` | `512` | Max sequence length |
| `--warmup N` | `2` | Warmup passes before timing |
| `--runs N` | `3` | Timed passes for median throughput |
| `--dtype DTYPE` | model default | Optional PyTorch dtype override (`float16`, `bfloat16`, `float32`) |
| `--compare-padded` | off | Also run `use_packed=False` on PyTorch to report speedup and `min_cos_vs_padded` |
| `-o`, `--output FILE` | stdout | Write JSON benchmark summary to file |
| `--local-files-only` | off | Do not contact Hugging Face Hub |

## 3. Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `VJET_API_KEY` | `vjet serve`, `EmbeddingClient` | Fallback Bearer API key when `--api-key` / `api_key=` is omitted |
| `HF_ENDPOINT` | Hugging Face Hub client | Custom mirror URL (e.g. `https://hf-mirror.com`) |
| `HF_HUB_OFFLINE` | Hugging Face Hub client | Set to `1` to force offline Hub access globally |
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` | PyTorch ROCm | Set to `1` on AMD RDNA 3.5 to enable AOTriton efficient attention |
