---
name: numerical-parity-check
description: Check numerical and ranking consistency of VJet dense and rerank outputs across code changes, kernels and backends. Use when modifying pooling, packing, kernels, ONNX export or quantization to prove accuracy did not regress.
---

# Numerical Parity Check

Throughput or speed claims without an accuracy check are incomplete. Choose the right comparison metric for each paradigm; applying one blanket threshold across all paradigms hides bugs.

## Metrics per paradigm

| Paradigm | Primary metric | What to watch out for |
| --- | --- | --- |
| Dense | Per-sample cosine similarity (and optional L2 norm) | Comparing normalized vs unnormalized vectors; forgetting `query=True` prompt prefix; wrong model |
| Sparse | `encode_sparse` returns `list[dict[int, float]]` keyed by token id: compare token-id set recall and weight cosine | Comparing dict positions instead of `token_id` keys; different head path |
| ColBERT | `encode_colbert` returns one 2D tensor per text (different token lengths): compare MaxSim or aligned-token cosine | Flattening per-sequence lists into one matrix; padding positions leaking into vectors |
| Rerank | Score Pearson correlation, top-k overlap and `index` mapping | Treating raw logits as probabilities; comparing position 0 after sorting against a differently ordered list |

`index` rule: `CrossEncoderReranker.rank` and `EmbeddingClient.rerank` return `{"index": <position in the original documents list>, "score": ...}` sorted by `(-score, index)`. The bundled `check_parity.py --kind rerank` compares scores element-wise at their list positions, so when comparing two `rank()` outputs feed both candidate lists with the **same input documents and `top_k`** so position i refers to the same rank slot. To verify document identity, compare sets of `index` for the top-k items.

## Bundled comparison script (stdlib only)

`scripts/check_parity.py` needs no torch or numpy. It accepts a JSON file containing `{"data": ...}` (VJet `encode` CLI output), `{"results": [...]}` or a bare list:

```bash
# Dense vectors: check minimum per-sample cosine >= threshold
python .claude/skills/numerical-parity-check/scripts/check_parity.py \
  --ref ref_dense.json --candidate new_dense.json --kind dense --min-cos 0.999

# Rerank scores: check correlation and top-5 position overlap
python .claude/skills/numerical-parity-check/scripts/check_parity.py \
  --ref ref_rerank.json --candidate new_rerank.json --kind rerank --min-pearson 0.98 --min-top-overlap 0.8
```

Exit code is `0` when parity passes and `1` when any metric falls below threshold. It prints a JSON summary of the measured metrics so you can paste real numbers into your report.

## Recommended verification workflow

1. Fix a deterministic input corpus covering edge cases: very short string, long string requiring truncation, mixed lengths in one batch, duplicate documents (test tie-breaking by `index`), and query vs document prompt prefix.
2. Save the baseline output from the current main/known-good revision to a JSON file before editing code.
3. Run the same input batch through the modified code (or the new backend: packed vs padded, torch vs ONNX, FP32 vs INT8) and save to another JSON file.
4. Run `check_parity.py` with explicit thresholds chosen before you see the result. Typical starting points (adjust to model and quantization precision and state your choice):
   - Same algorithm refactor (no math change intended): `--kind dense --min-cos 0.99999`.
   - New kernel or packed layout change: dense cosine >= 0.999 on FP32 (or >= 0.995 on FP16), rerank Pearson >= 0.999.
   - INT8 quantization: dense cosine >= 0.99 and rerank top-k overlap >= 0.8 on a representative corpus.
5. Roll back on failure. Do not loosen a threshold after seeing a failure just to make the check pass; loosen only with a written justification and human agreement when quantization or dtype precision genuinely explains the gap.

## Unit-level checks in the repo

For fast CI checks that must pass without torch or GPU, add small pure-Python tests to `tests/` using fixed synthetic vectors. Use real-weight parity runs on a dedicated machine for integration evidence.
