---
name: vector-benchmark-discipline
description: Run valid throughput and latency benchmarks for VJet dense, sparse, ColBERT and reranking workloads across PyTorch, ONNX and HTTP backends. Use when measuring speedups, comparing backends, reporting tokens/s or samples/s, or investigating a claimed benchmark result.
---

# Vector Benchmark Discipline

Benchmark numbers that ignore warmup, cache state, padding waste or accuracy are misleading. Follow the rules below for every run you report.

## Existing harnesses first

Do not write a new benchmark script if one of these already covers the question:

- `benchmarks/bench.py` (synthetic texts, HF vs `EmbeddingEngine`):
  ```bash
  PYTHONPATH=src python benchmarks/bench.py \
    --model /path/to/bge-m3 --device cuda --batch-size 32 --num-texts 512 \
    --max-length 512 --warmup 3 --dtype float16 --json-out benchmarks/results/my-run.json
  ```
- `benchmarks/compare_backends.py` (multi-backend `hf`, `ours_packed`, `ours_padded` plus external HTTP endpoints; `--corpus` is a JSON object with a `"pool"` list of strings):
  ```bash
  PYTHONPATH=src python benchmarks/compare_backends.py \
    --model /path/to/bge-m3 --corpus /path/to/corpus.json --n-large 2048 \
    --max-length 1024 --dtype float16 --device cuda \
    --backends hf,ours_packed,ours_padded \
    --http-endpoint tei=http://127.0.0.1:8080/embed \
    --local-files-only --out benchmarks/results/my-compare.json
  ```
- `benchmarks/concurrency_bench.py` (HTTP concurrency sweep against a running server; `--concurrency` accepts comma-separated integers):
  ```bash
  python benchmarks/concurrency_bench.py \
    --url http://127.0.0.1:8000 --api-mode openai --model default \
    --concurrency 1,8,32 --requests 200 --warmup 20 --out benchmarks/results/http-conc.json
  ```

## Measurement rules

1. **Correctness before timing.** Pair every throughput number with `min_cos_vs_hf` (minimum per-sample cosine vs the HF reference) or an explicit equivalence check. Never report a faster number whose output was wrong, truncated differently or unpooled.
2. **Separate the three benchmark layers and label them:**
   - In-process pure encode (model already loaded, tensors on device): fastest numbers, never compare directly with HTTP numbers.
   - In-process end-to-end with tokenization: state whether tokenizer time is inside the timed region.
   - HTTP client-visible latency/throughput: state whether closed-loop or open-loop, client concurrency, serialization (`orjson` vs stdlib) and whether client and server run on the same host.
3. **Warmup and JIT compilation.** Run `warmup` iterations covering the same shape buckets as the measured run so Triton JIT, cuDNN autotune and ONNX Runtime session optimization finish before timing starts. First-call compile time is reported separately if requested, never mixed into steady-state medians.
4. **Cold cache awareness.** Repeating the exact same tensor allocations and L2-resident buffers overestimates memory-bound kernel speed. For microbenchmarks, rotate over several input batches whose combined footprint exceeds the GPU L2 cache. State whether numbers are L2-hot or cold-L2.
5. **Clean timing region.** Exclude model loading, ONNX session creation, tokenizer construction and random text generation. On GPU call `torch.cuda.synchronize()` right before starting and right after stopping the clock, not after every batch inside a per-batch latency average unless measuring latency explicitly.
6. **Do not mix CPU and GPU, or different precisions/dtypes.** `float32` vs `float16` vs ONNX `int8` are different comparison arms and must be labeled per row. Keep `max_length`, truncation and `batch_size` / `max_tokens` settings comparable across arms and note which side splits into smaller sub-batches.
7. **Batch and shape sweep.** Report a grid rather than one cherry-picked shape: short/medium/long lengths (for example 64, 256, 1024 tokens), multiple batch sizes, and note padding waste. Packed varlen (`use_packed=True`) and padded (`use_packed=False`) should be compared at the same input distribution.
8. **Fair multi-backend runs.** Run backends one at a time on the same idle device; stop one HTTP server before starting the next on the same port. Never compare a GPU run against a CPU run in one speedup percentage without an explicit label. Check other GPU tenants first; on shared machines never kill another user's job to free a device.
9. **Report dispersion, not just a mean.** Use median over repeated samples plus min/max or p90. If repeat-to-repeat spread is > 5%, investigate thermal throttling, clock boost or background processes before claiming a small win.

## Reporting and archiving

Every reported row or JSON file must include: date, commit SHA, GPU model (or CPU model), torch/onnxruntime versions, model checkpoint, dtype, `max_length`, batch size, warmup count, number of timed iterations, timing region boundary, throughput unit (`samples/s` or `tokens/s` vs `requests/s`), and `min_cos_vs_hf` when comparing outputs.

Save raw JSON under `benchmarks/results/` only after sanitizing paths and machine identifiers (no home directories or internal host names). [docs/benchmarks.md](../../../docs/benchmarks.md) is the single source of truth for summary tables; do not paste full result tables into multiple READMEs.

Reference: [benchmarks/README.md](../../../benchmarks/README.md) and [docs/benchmarks.md](../../../docs/benchmarks.md).
