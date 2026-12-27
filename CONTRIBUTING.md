# Contributing to VJet

Thanks for your interest in contributing to **VJet**.

## Development setup

The base package has zero mandatory dependencies, so most tests (profiles, batching, sparse helpers, HTTP server, CLI, client, fixtures) run on pure stdlib Python:

```bash
pip install --no-deps -e .

# Standard test command (works with or without torch installed)
python -B -m unittest discover -s tests

# Release audit (links, syntax, lazy import, extras, privacy, isolated ONNX probe)
python -B scripts/audit_release.py .
```

- Without `torch`/`transformers`, torch-dependent tests (`test_engine_fixes.py`, `test_rerank_st.py`) skip cleanly via `unittest.skipUnless`.
- With CPU torch + transformers installed (`pip install torch --index-url https://download.pytorch.org/whl/cpu` plus `transformers numpy`), the **same** `unittest discover` command runs all 137 tests including engine packing, kernel restore, concurrency and reranker tests.
- For ONNX isolated checks (`onnxruntime`, `tokenizers`, `numpy`), `python -B scripts/audit_release.py .` runs an in-process probe that blocks `torch` and `transformers` imports.

For docs preview, install Node.js >= 18 and run `npm install && npm run docs:dev` (build check: `npm run docs:build`).

## Extending VJet

VJet is organized in four layers (see [docs/architecture.md](docs/architecture.md)):

1. **Adding a model family (Layer 1)**: register a `ProfileBuilder` with `vjet.register_profile_builder(model_type, builder)` and add a unit test in `tests/test_stdlib.py` or `test_profiles_real.py`. Models with `1_Pooling/config.json` already run via the generic padded fallback.
2. **Adding a packed varlen accelerator (Layer 2)**: implement `forward_pack(model, tokenizer, id_lists, *, use_fused_rotary=..., max_tokens=...) -> Tensor` and register a `PackedAdapter` via `vjet.register_packed_adapter(name, PackedAdapter(..., model_types=(...), ...))`. `resolve_packed_adapter` matches by the adapter's declared fields — no core `if` chain edits needed.
3. **Performance PRs**: include before/after serial numbers on identical hardware, corpus, `dtype` and `max_length`, plus peak VRAM, cold start and worst-case cosine parity (`min_cos_vs_hf`). Do not use prefix caching on repeated online batches to claim latency wins.

## Pull request guidelines

- Keep PRs focused on one logical change.
- Ensure `python -m unittest discover -s tests`, `python -B scripts/audit_release.py .` and (when editing `docs/` or `package.json`) `npm run docs:build` pass.
- Never commit model weights, personal/private paths, internal host codenames, or API keys.
- Match surrounding file line endings (CRLF vs LF).
