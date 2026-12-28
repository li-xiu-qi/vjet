---
name: add-model-or-adapter
description: Onboard a new model family, backbone architecture, pooling mode or kernel packing strategy into VJet through ModelProfile and PackedAdapter registries. Use when adding or debugging model support in VJet, extending model_types, writing forward_pack or mapping prefixes, pooling and heads.
---

# Add a Model or Adapter

## Architecture contract

VJet separates model description from execution kernels:

- Layer 1 (`src/vjet/profiles.py`): `ModelProfile` and `register_profile_builder(model_type, builder)`.
- Layer 2 (`src/vjet/backends.py`, `src/vjet/varlen.py`): `PackedAdapter` and `register_packed_adapter(name, adapter)` supply packed varlen execution.
- Layer 3 (`src/vjet/pooling.py`, `sparse.py`, `colbert.py`, `rerank.py`): task math and heads.
- Layer 4 (`src/vjet/engine.py`, `cli.py`, `server.py`): facades and entrypoints.

Never add family-specific `if model_type == ...` chains in `engine.py` or `backends.py`. Extend the registries.

## ModelProfile fields

`ModelProfile` (`profiles.py`) is a frozen dataclass:

| Field | Meaning |
| --- | --- |
| `name` | Profile name label |
| `family` | Logical family label used for lookup and reporting |
| `model_type` | Hugging Face `config.json` `model_type` key |
| `pooling` | Pooling mode (`"mean"`, `"cls"`, `"last"`, etc., see `pooling.py`) |
| `query_prefix` / `document_prefix` | Prompt strings prepended for query vs document encoding |
| `normalize` | L2-normalize dense output by default |
| `supports_sparse` | Whether lexical weight heads are expected |
| `causal` | Use causal attention layout for packing |
| `dtype` | Default dtype string (`"float16"`) |
| `max_length` | Default max token length |
| `adapter` | Optional explicit `PackedAdapter` name override |
| `trust_remote_code` | Whether HF custom modeling code is required |

`ProfileBuilder` is called as `builder(config_dict, model_dir, st_config, pooling_config, max_length, adapter_name, trust_remote_code) -> ModelProfile`. Follow the signature of the existing `_build_<family>` functions in `src/vjet/profiles.py` instead of guessing argument positions.

## PackedAdapter fields

`PackedAdapter` (`backends.py`) is a dataclass with these fields:

- `name: str`: registry key (for example `"qwen3"`).
- `pooling_position: str`: `"last"` for causal last-token models, `"first"` for CLS models.
- `forward_pack`: callable `(model, tokenizer, id_lists, *, use_fused_rotary) -> Tensor` producing hidden states.
- `model_types: tuple[str, ...] = ()`: `config.json` `model_type` values mapped to this adapter.
- `pooling: str | None = None`: restrict to a pooling mode (e.g. `"cls"`), `None` means any.
- `supports_remote_code: bool = True`: set `False` for adapters that require native HF classes.
- `install_kernels`: optional callable returning a restore callback (or `None`) that swaps fused norm / activation kernels.
- `supports_fused_rotary: bool = False`: set `True` only if `forward_pack` honors `use_fused_rotary`.

## Steps

1. Check what is already registered before writing code:
   ```python
   from vjet.profiles import list_registered_model_types
   from vjet.backends import list_packed_adapters
   print(list_registered_model_types())
   print(list_packed_adapters())
   ```
2. Prefer extending an existing builder or adapter. If the new model shares attention and packing geometry with an existing `model_types` tuple entry, add the `model_type` there or map the config in the builder instead of cloning a whole file.
3. If the model needs a new family:
   - Add `_build_<family>` in `src/vjet/profiles.py` returning `ModelProfile`. Inspect `1_Pooling/config.json` and `sentence_transformers_config.json` / module config JSON if present; reuse `_prompt_prefixes` and `_infer_pooling` helpers already in `profiles.py` if applicable.
   - Register it in the builder table / `register_profile_builder(model_type, _build_<family>)` following existing builders in `profiles.py`.
   - Register a `PackedAdapter` in `src/vjet/backends.py` with `model_types=(...,)` and `pooling_position` matching the model's pooling. If the model only runs on the padded path or ONNX, leave `adapter=None` and verify the padded path in `engine.py`.
4. If the family needs optional Python packages, put them in an extra in `pyproject.toml` (never add hard packages to top-level `dependencies`), and raise a clear error naming that extra when loading fails.
5. Update [docs/models.md](../../../docs/models.md) with verified model families and boundaries, and add a unit test under `tests/` that runs without torch (config/profile resolution or `ModelProfile` construction) so `python -B -m unittest discover -s tests` passes even under `python -S`.

## Hard rules

- Lazy imports: do not import `torch`, `transformers`, `numpy` or `triton` at module top level of `vjet/__init__.py`, `profiles.py`, `batching.py`, `sparse.py`, `backends.py` or `server.py`. `scripts/audit_release.py` blocks violations.
- Preserve `local_files_only=True` default in `EmbeddingEngine` and `CrossEncoderReranker`. Pass `local_files_only=False` only when the caller or docs explicitly want Hub downloads.
- Any monkeypatched kernels installed via `install_kernels` must be restored on `close()` and in `finally` on exception. `EmbeddingEngine` also supports context-manager `with` usage.

## Verification before claiming support

1. Stdlib suite and release audit on the dev machine:
   ```bash
   python -B -m unittest discover -s tests
   python -B scripts/audit_release.py .
   ```
2. On a dedicated machine with the model weights (use a local directory to keep runs reproducible and offline-friendly):
   - Compare dense embeddings against Hugging Face `AutoModel` with the same pooling, normalization and prompt prefix: cosine similarity should be >= 0.99 per sample on representative inputs (batch size 1 and >1, short and long sequences).
   - Exercise both packed (`use_packed=True`) and padded (`use_packed=False`) paths and compare them directly.
   - If sparse or ColBERT heads exist, pass `sparse_weight_path` / `colbert_weight_path` (or rely on documented auto-detection for that family) and verify `encode_sparse` / `encode_colbert` separately; `encode_hybrid` raises `ValueError` if the head is not loaded.
   - Verify `close()` restores any replaced kernels so a second `EmbeddingEngine` instance behaves cleanly.

Report the exact model repo or local checkpoint, `model_type` value, pooling mode, prompt prefix and measured min cosine in your summary.
