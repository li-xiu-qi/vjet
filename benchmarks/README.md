# Benchmark Scripts

Full measured tables, fair-comparison methodology and links to archived raw JSONs live in **[`docs/benchmarks.md`](../docs/benchmarks.md)** (single source of truth). Raw archived JSON files are in [`results/`](results/).

## Fair comparison rules

1. Run backends strictly one at a time on the same device; stop each server before starting the next.
2. Use separate subprocesses per backend when `transformers` versions differ.
3. Record `dtype`, `max_length`, batch size / `max_tokens`, and `min_cos_vs_hf` alongside throughput.
4. Label in-process vs HTTP throughput explicitly; never mix them in one column without a mode label.

## `bench.py` — quick synthetic check

Requires no external corpus; compares HF Transformers vs `EmbeddingEngine` on synthetic batches:

```bash
PYTHONPATH=src python benchmarks/bench.py \
  --model BAAI/bge-m3 --batch-size 32 --num-texts 512 --max-length 512 \
  --json-out results/bge-m3-quick.json
```

## `compare_backends.py` — multi-backend and HTTP comparison

Corpus JSON must contain a `"pool"` list of strings. `--backends` accepts comma-separated values among `hf`, `ours_packed`, `ours_padded`; external HTTP endpoints attach via `--http-endpoint name=url`.

```bash
PYTHONPATH=src python benchmarks/compare_backends.py \
  --model /path/to/model \
  --corpus /path/to/corpus.json \
  --n-large 2048 --max-length 1024 \
  --backends hf,ours_packed,ours_padded \
  --http-endpoint tei=http://127.0.0.1:8080/embed \
  --local-files-only \
  --out results/my-run.json
```

`concurrency_bench.py` exercises concurrent HTTP clients against a running server. Before publishing new numbers here, sanitize JSON paths (no personal home directories or root-owned local model paths or internal host names); `python -B scripts/audit_release.py .` enforces this in CI.
