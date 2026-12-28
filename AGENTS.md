# AGENTS.md — working on VJet

## Project summary
VJet is a lightweight multi-paradigm vector inference engine (`src/vjet/`). Layer 1 `profiles.py` (`ModelProfile`, `register_profile_builder`), Layer 2 `backends.py` + `varlen.py` (`PackedAdapter` registry) + `kernels/qwen3.py` (Triton) + `onnx_backend.py` (ONNX Runtime), Layer 3 `pooling.py` / `sparse.py` / `colbert.py` / `rerank.py` / `multimodal.py`, Layer 4 `engine.py` / `cli.py` / `server.py` / `st_compat.py` / `client.py`.

## Commands (run from repo root)
- Install minimal: `pip install --no-deps -e .`
- Unit tests (works with or without torch): `python -B -m unittest discover -s tests`
- Release audit (must pass before PR/commit): `python -B scripts/audit_release.py .` (positional root arg, e.g. `.`)
- Docs dev / build: `npm install` then `npm run docs:dev` / `npm run docs:build` (Node 20 recommended in CI)
- Optional ONNX check: install `onnxruntime`, `tokenizers`, `numpy` so `audit_release.py`'s isolated ONNX probe runs (it skips automatically when `onnxruntime`/`tokenizers` are absent).

## Engineering rules
- Do not import `torch`, `transformers`, `numpy` or `triton` at top level of `vjet/__init__.py`, `profiles.py`, `batching.py`, `sparse.py`, `backends.py` or `server.py`. Keep `vjet` lazy-import clean.
- Third-party extensions go through `register_profile_builder` and `register_packed_adapter` (declarative `PackedAdapter` fields), never family-specific `if` chains in `backends.py` or `engine.py`.
- Preserve `local_files_only=True` default in `EmbeddingEngine` and `CrossEncoderReranker`; `EmbeddingEngine` must restore monkeypatched kernels in `finally` and on `close()`.
- HTTP 500 responses must never leak internal exception strings or tracebacks to clients; log them on server stderr.
- Documentation single sources: benchmark tables live in `docs/benchmarks.md` (do not duplicate full tables into `benchmarks/README.md`). VitePress builds `docs/` with `ignoreDeadLinks` left at default `false`.
- Never commit model weights (`*.safetensors`, `*.onnx`, `*.pt`), personal home paths (personal home or root home directories), internal machine names or API keys — `audit_release.py` checks these.

## Skills in this repository

Canonical skill files are real directories and files (no symlink farms or duplicate `.agents` copies):

- `skills/vjet/SKILL.md`: user-facing usage skill. Point an external coding assistant to this file when it writes code that calls VJet (install extras, entrypoint choice, return shapes, parameter pitfalls).
- `.claude/skills/`: contributor and performance-engineering skills for working inside this repo:
  - `add-model-or-adapter`: onboard a model family via `register_profile_builder` and `PackedAdapter` without `if` chains in `engine.py`.
  - `vector-benchmark-discipline`: measure throughput and latency with cold caches, warmup, clean timing regions and numerical checks.
  - `profile-bottleneck-triage`: use torch profiler and `scripts/profile_encode.py` to separate device kernel time from host/sync overhead.
  - `onnx-export-and-quant-verify`: export FP32/INT8 ONNX cleanly and verify layout, permissions and numerical parity.
  - `numerical-parity-check`: compare dense and rerank outputs before and after changes with `scripts/check_parity.py`.

## Skill and instruction hygiene

- Budgets enforced by `scripts/audit_release.py`: `AGENTS.md` at most 200 lines, every `SKILL.md` at most 300 lines, `name` equal to its directory name (lowercase hyphen, max 64 chars), non-empty `description` stating what it does and when to use it, `CLAUDE.md` containing only `@AGENTS.md`.
- Add a rule only when an agent fails without it. One-off bugs belong in an audit check or unit test assertion, not a new prose rule.
- Do not copy doc tables or config snapshots into skills; link `docs/` pages and prefer short verified commands over long prose.
- Keep skill examples free of personal paths, internal host names and unverified flags.
