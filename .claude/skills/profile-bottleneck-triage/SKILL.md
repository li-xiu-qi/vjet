---
name: profile-bottleneck-triage
description: Profile VJet encoding workloads with torch.profiler to locate GPU kernel, memory transfer, host sync or Python overhead bottlenecks before optimizing. Use when throughput or latency is below expectation, a kernel or packing change does not speed things up, or CPU and GPU time do not add up.
---

# Profile Bottleneck Triage

Do not optimize code you have not measured. VJet inference bottlenecks differ from autoregressive LLM serving: VJet has no autoregressive KV-cache decode loop, so time is dominated by backbone linear/attention kernels, padding waste, pooling/sparse/colbert post-processing, and host-device synchronization.

## Quick trace capture

Use the bundled script (runs on CPU or CUDA; `--local-files-only` is off by default in this script only for convenience, pass it on offline machines):

```bash
PYTHONPATH=src python .claude/skills/profile-bottleneck-triage/scripts/profile_encode.py \
  --model /path/to/bge-m3 --device cuda --batch-size 32 --max-length 256 \
  --steps 10 --warmup 5 --local-files-only --trace-out /tmp/vjet-profile-trace.json
```

The script prints JSON with:

- `wall_ms_per_step`: synchronized wall-clock time per `encode()` call after warmup;
- `cpu_self_ms_total` and `device_self_ms_total`: total self CPU and device operator time across all profiled events, plus the top tables `top_device_ops` / `top_cpu_ops` for breakdown;
- `memcpy_h2d_ms_total` / `memcpy_d2h_ms_total`: host-device copy totals;
- `sync_events`: count of blocking synchronization / scalar read operators (for example `aten::item` or `cudaStreamSynchronize`).

Open `/tmp/vjet-profile-trace.json` in Perfetto or `chrome://tracing` to see GPU idle gaps and stream concurrency.

## How to read the results

1. **GPU busy ratio = `device_self_ms_total / wall_ms_total` (approximate; streams can overlap).**
   - Low ratio on CUDA (`< 0.7`) with small batches or short texts usually means host overhead or Python/tokenizer time dominates: compare `use_packed=False` (`--no-packed`), larger `--batch-size` or ONNX Runtime. Check whether per-batch `.tolist()` or `.cpu()` calls force syncs.
   - High ratio means optimize the heavy device operators themselves.
2. **Top operator table vs theoretical cost.**
   - Dominant `mm` / `bmm` / `addmm` (GEMM) time: check padding ratio (packed varlen vs padded, length-sorted batching), dtype (`float32` vs `float16`/`bfloat16`) and whether Triton fused kernels (`--no-packed` comparison) actually engage for that `model_type`.
   - Large `elementwise` / `copy` / `cat` / `index_select` time relative to GEMM: fusion opportunity or redundant reshaping in pooling or heads.
   - Large `Memcpy HtoD` / `DtoH`: intermediate tensors or token weight dictionaries are moving to CPU too often. Keep tensors on device until the final output.
3. **Host sync traps.** Every `.item()` or Python `float(tensor)` or GPU-dependent `if` branch stalls the launch pipeline. Check `sync_events` before and after a change; do not add new host syncs on the steady-state encode path.
4. **CPU tokenizer bottleneck.** Tokenization runs on CPU and is not in `torch.profiler` CUDA kernels. Time `engine.tokenizer(texts, truncation=True, max_length=engine.max_length)` separately before blaming the model.
5. **ONNX path.** `torch.profiler` only sees PyTorch execution. For `OnnxEmbeddingEngine`, benchmark wall-clock batch sweeps in a clean `.[onnx]` environment and tune `intra_op_num_threads` / `max_batch_tokens`.

## Optimization loop

For each iteration, follow one-variable discipline:

1. Capture a baseline trace and a correctness snapshot (save embeddings or scores from the exact input batch).
2. State a hypothesis tied to an observed row in the trace (which operator or host gap you expect to shrink and by how much).
3. Make one minimal change; verify output parity first (see `numerical-parity-check`).
4. Re-run the identical command and compare `wall_ms_per_step` and the target operator's self time.
5. Keep the change only if the wall-time improvement exceeds run-to-run noise and correctness holds; otherwise revert.

Run heavy or multi-GPU profiling on a dedicated machine with free GPU capacity, never as a sustained stress run on a workstation main GPU.
