# Changelog

All notable changes to **VJet** are documented in this file.

## [0.1.0] - 2026-12-27

Initial release preparation.

### Features

- **Layer 1 profiles (`profiles.py`)**: `ModelProfile` dataclass, `register_profile_builder` for `xlm-roberta`, `bert`, `mpnet`, `qwen3`, `qwen2`, `gemma3_text`/`gemma2`/`gemma`, `jina_embeddings_v5`, `modernbert`, `nomic_bert`, `new`, plus generic `1_Pooling/config.json` fallback and auto-detected `trust_remote_code` for `auto_map` models.
- **Layer 2 execution (`backends.py`, `varlen.py`, `kernels/qwen3.py`)**: declarative `PackedAdapter` registry matched by adapter-declared `model_types`/`pooling`/`supports_remote_code`; built-in packed `varlen_attn` adapters for `qwen3` (with fused Triton RMSNorm / rotary / SwiGLU), `qwen2`, and `xlmr` (CLS, non-remote-code); automatic length-sorted padded fallback on CPU, ROCm or when `varlen_attn` is unavailable.
- **`EmbeddingEngine`**: `encode`, `encode_sparse`, `encode_colbert`, `encode_with_sparse`, one-pass `encode_hybrid` (dense + sparse + ColBERT with `HybridOutput` TypedDict), Matryoshka `output_dimension`, `return_tensors="np"|"pt"` direct tensor/NumPy returns without Python list round-trips, `count_tokens`, thread-safe lock and deterministic `close()` restoring patched kernels and freeing CUDA memory.
- **ONNX Runtime backend (`onnx_backend.py`)**: `OnnxEmbeddingEngine` and `OnnxReranker` using Rust `tokenizers.Tokenizer` directly (no `transformers` required when `tokenizer.json` exists), `enable_mem_pattern=False`, physical-core threads, `max_batch_tokens` batching, provider routing for CUDA/ROCm/DirectML/CPU; `export_onnx_model` utility (`[export]` extra, local directory or Hub repo id via `snapshot_download`, models >2 GB consolidated into a single `model.onnx.data` sidecar instead of per-tensor shard files).
- **Reranking (`rerank.py`)**: `CrossEncoderReranker` for sequence-classification logits (length-sorted by default) and CausalLM Yes/No models using the model `chat_template`, left padding + left truncation, `P(yes)` probabilities, and platform-appropriate default dtype (`float16` on CUDA, `float32` on CPU).
- **Multimodal (`multimodal.py`)**: `MultiModalEncoder` for `jina-embeddings-v4` text/image single and multi-vectors with task LoRA switching.
- **Serving & clients (`server.py`, `cli.py`, `client.py`, `st_compat.py`)**: stdlib HTTP/1.1 keep-alive server with OpenAI `/v1/embeddings` (float/base64), TEI `/embed`, TEI `/rerank` and Cohere/Jina `/v1/rerank`, `/health`, `/info`, `/metrics`, `/v1/models`; optional `orjson` serialization; constant-time Bearer auth (`api_key` or `VJET_API_KEY`); CORS; concurrent in-flight POST limit (`max_queue`, 0 disables); internal 500 tracebacks kept on server stderr; graceful `SIGINT`/`SIGTERM` shutdown; `vjet serve` / `vjet encode` / `vjet rerank` CLI (all three support `--backend auto|torch|onnx` with pure-ONNX auto-detection; `rerank` supports `--doc`/`--file` and `--top-k`); stdlib `EmbeddingClient` (`api_key` or `VJET_API_KEY` Bearer auth, `rerank(query, documents, top_k=...)` matching local reranker signatures, exported from top-level `vjet`); `SentenceEncoder` compatibility wrapper. All engines and rerankers support `with` context management; `HybridOutput` is exported from top-level `vjet`. Missing-extra lazy import errors name the extra to install, and `local_files_only=True` cache misses explain `local_files_only=False`.

### Quality gates

- Standard `python -m unittest discover -s tests` passes both in stdlib-only environments (torch-dependent tests auto-skip) and with torch installed.
- `scripts/audit_release.py` checks syntax, lazy imports, all-repo Markdown links and GitHub `blob`/`raw` self-links, CLI flags in README (including `rerank`), extras, privacy patterns, and an isolated ONNX probe with `torch`/`transformers` blocked.
- VitePress documentation site in `docs/` deployed to GitHub Pages via GitHub Actions.
