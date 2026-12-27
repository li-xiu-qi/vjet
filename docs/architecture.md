# Architecture

VJet is organized into four layers so model metadata, packed kernels, task heads, and HTTP protocols can evolve independently. The names below match the actual modules and symbols in `src/vjet/` — there are no hidden "Head" classes in Layer 3; Layer 3 is a set of functions and standalone model wrappers called by the orchestration layer.

```text
Layer 4: Public facades & serving
  EmbeddingEngine (engine.py) · CrossEncoderReranker (rerank.py) · MultiModalEncoder (multimodal.py)
  SentenceEncoder (st_compat.py) · cli.py (vjet serve / encode) · server.py (HTTP routes)
Layer 3: Pooling, task math & rerank wrappers
  pooling.py (cls/mean/last_token pool + packed variants) · sparse.py (aggregate_sparse, sparse_dot)
  colbert.py (linear head loader, encode_colbert_tokens, maxsim) · rerank.py · multimodal.py
Layer 2: Execution backends & kernels
  backends.py (PackedAdapter registry, resolve_packed_adapter, call_adapter_forward)
  varlen.py (built-in qwen3 / qwen2 / xlmr packed forwards, budget_packs)
  kernels/qwen3.py (Triton RMSNorm / rotary / SwiGLU) · onnx_backend.py (ONNX Runtime engines)
Layer 1: Declarative model profiles
  profiles.py (ModelProfile dataclass, register_profile_builder, load_local_profile,
               1_Pooling generic fallback) · batching.py (length/budget helpers)
```

## Layer 1 — Model protocol registry (`profiles.py`)

- `ModelProfile` is a frozen dataclass describing `family`, `model_type`, `pooling` (`cls` / `mean` / `last`), `causal`, `query_prefix`, `document_prefix`, `normalize`, `supports_sparse`, `dtype`, `max_length`, and `trust_remote_code`.
- `register_profile_builder(model_type, builder)` maps a Hugging Face `config.json` `model_type` to a `ModelProfile` builder. It is also used for third-party model types without editing `profiles.py`.
- Unlisted `model_type` values fall back to a generic profile when `1_Pooling/config.json` is present; otherwise `ValueError`.

## Layer 2 — Execution backends & kernel dispatch (`backends.py`, `varlen.py`, `onnx_backend.py`)

- `PackedAdapter` is a frozen dataclass with fields:
  - `name`: registry key (e.g. `"qwen3"`).
  - `pooling_position`: `"last"` or `"first"`.
  - `forward_pack`: callable `(model, tokenizer, id_lists, *, use_fused_rotary=..., max_tokens=...) -> Tensor(total_tokens, hidden)`.
  - `model_types`: explicit `model_type` tuple to match (e.g. `("xlm-roberta",)`); if empty, matches `profile.family == name` or `profile.model_type == name`.
  - `pooling`: optional required pooling mode (`"cls"` for XLM-R packed).
  - `supports_remote_code`: `False` skips `trust_remote_code` models (XLM-R packed sets `supports_remote_code=False`).
  - `install_kernels`: optional `(model, *, use_fused_norm, use_fused_swiglu) -> restore_fn` scope.
  - `supports_fused_rotary`: enables fused rotary when available.
- **Declarative dispatch**: `resolve_packed_adapter(profile)` iterates `_PACKED_ADAPTERS.values()` calling `adapter.matches(profile)`. There is **no hardcoded family `if` chain** — calling `register_packed_adapter(name, adapter)` (from `vjet` top-level exports too) makes a new architecture eligible for packed execution immediately.
- **Packed execution**: `EmbeddingEngine._encode_packed_core` groups tokenized ids once per request under `(max_tokens, batch_size)` and calls the adapter's `forward_pack` directly per group (no nested re-batching, no `list` round-trip for tensors). Kernel patching is wrapped in `try/finally` under `self._infer_lock` so concurrent requests never overlap a monkeypatch scope.
- **Hardware fallback**: `_supports_packed()` checks CUDA device, `has_varlen_attn()`, and `resolve_packed_adapter(profile)`. ROCm (without `varlen`), CPU, or unsupported profiles use the length-sorted padded path automatically.
- **ONNX Runtime backend (`onnx_backend.py`)**: `OnnxEmbeddingEngine` and `OnnxReranker` load `tokenizer.json` directly via Rust `tokenizers.Tokenizer` (no `torch` or `transformers` import needed when `tokenizer.json` exists and `tokenizers` is installed; falls back to `transformers.AutoTokenizer` otherwise). Session options disable `enable_mem_pattern`, default `intra_op_num_threads` to physical cores, and use `max_batch_tokens` budget slicing. `export_onnx_model` is a separate utility requiring `torch` + `transformers` + `onnx` (`pip install "vjet[export]"`).

## Layer 3 — Task math (`pooling.py`, `sparse.py`, `colbert.py`, `rerank.py`, `multimodal.py`)

- `pooling.py`: pure PyTorch pooling functions (`cls_pool`, `last_token_pool`, `mean_pool`, and packed counterparts).
- `sparse.py`: stdlib-only `aggregate_sparse` (ReLU weights already applied by engine, max per token id, skips special/padding ids) and `sparse_dot` — shared by engine and unit tests without importing `torch`.
- `colbert.py`: `load_colbert_head` (`colbert_linear.pt` → bias-free `Linear`), `encode_colbert_tokens`, and `maxsim_score(s)`. Note that `colbert_linear` and `sparse_linear` are `torch.nn.Linear` modules owned directly by `EmbeddingEngine`, not wrapper classes.
- `rerank.py`: `CrossEncoderReranker` handles sequence-classification logits and CausalLM Yes/No probabilities.

## Layer 4 — Facades, CLI & HTTP (`engine.py`, `server.py`, `cli.py`, `st_compat.py`)

- `EmbeddingEngine` orchestrates dense / sparse / ColBERT / hybrid passes and owns a `threading.RLock` (`thread_safe = True`). `encode(..., return_tensors="np"|"pt")` returns tensors/arrays directly.
- `SentenceEncoder` (`st_compat.py`) wraps `EmbeddingEngine` for Sentence-Transformers-style callers (`encode(..., convert_to_numpy=...)` etc.).
- `server.py` uses stdlib `ThreadingHTTPServer` (keep-alive HTTP/1.1) with routes:
  - OpenAI `/v1/embeddings` (`encoding_format` float/base64, `dimensions`, `usage`)
  - TEI `/embed` (`sparse`, `colbert`, `multi_vector`, `sparse_output`, `images`)
  - TEI `/rerank` (bare list `[{"index", "score", "text"?}]`) and Cohere/Jina `/v1/rerank` (`{"model", "results": [{"index", "relevance_score", "document"?}]}`)
  - `/health` (auth-exempt), `/info`, `/metrics`, `/v1/models`.
- `orjson` (optional `[http]` extra) serializes NumPy arrays directly (`OPT_SERIALIZE_NUMPY | OPT_NON_STR_KEYS`); without `orjson` it falls back to stdlib `json` with numpy/list conversion.
- Unexpected exceptions log full tracebacks to server stderr and return a generic `500 {"error": {"message": "Internal server error", "type": "server_error"}}` — internal exception strings and file paths are never sent to clients.
