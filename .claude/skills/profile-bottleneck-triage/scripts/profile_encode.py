#!/usr/bin/env python3
"""Capture a torch.profiler trace for VJet EmbeddingEngine.encode and print a summary."""

from __future__ import annotations

import argparse
import json
import time
from typing import TypedDict


class SummaryRow(TypedDict):
    key: str
    count: int
    self_cpu_ms: float
    self_device_ms: float


def _dev_time(ev) -> float:
    for attr in ("self_device_time_total", "self_cuda_time_total"):
        val = getattr(ev, attr, None)
        if val is not None:
            return float(val)
    return 0.0


def main() -> int:
    p = argparse.ArgumentParser(description="Profile VJet EmbeddingEngine.encode with torch.profiler.")
    p.add_argument("--model", required=True, help="Local model directory or model id.")
    p.add_argument("--device", default="cpu", help="cpu or cuda (default: cpu).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--dtype", default=None, help="Optional dtype passed to EmbeddingEngine (e.g. float16).")
    p.add_argument("--no-packed", action="store_true", help="Set use_packed=False in encode().")
    p.add_argument("--trace-out", default=None, help="Optional Chrome trace JSON output path.")
    p.add_argument("--local-files-only", action="store_true", help="Disable Hub downloads.")
    args = p.parse_args()

    if args.steps < 1 or args.warmup < 0 or args.batch_size < 1:
        raise SystemExit("steps and batch-size must be >= 1, warmup >= 0")

    import torch
    from torch.profiler import ProfilerActivity, profile
    from vjet import EmbeddingEngine

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device='cuda' requested but torch.cuda.is_available() is False")

    words = "vector engine benchmark throughput latency kernel packing tokenizer memory".split()
    base_text = " ".join(words * max(1, args.max_length // 8))
    texts = [f"{base_text} sample {i}" for i in range(args.batch_size)]

    with EmbeddingEngine(
        args.model,
        device=args.device,
        max_length=args.max_length,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    ) as engine:
        for _ in range(args.warmup):
            engine.encode(texts, use_packed=not args.no_packed)
        if args.device == "cuda":
            torch.cuda.synchronize()

        activities = [ProfilerActivity.CPU]
        if args.device == "cuda":
            activities.append(ProfilerActivity.CUDA)

        t0 = time.perf_counter()
        with profile(activities=activities, record_shapes=False, with_stack=False) as prof:
            for _ in range(args.steps):
                engine.encode(texts, use_packed=not args.no_packed)
            if args.device == "cuda":
                torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if args.trace_out:
            prof.export_chrome_trace(args.trace_out)

    rows: list[SummaryRow] = []
    sync_keys = ("aten::item", "_local_scalar_dense", "cudaStreamSynchronize", "cudaDeviceSynchronize")
    sync_events = 0
    cpu_self_ms_total = 0.0
    dev_self_ms_total = 0.0
    h2d_ms = 0.0
    d2h_ms = 0.0
    for ev in prof.key_averages():
        dt = _dev_time(ev)
        ct = float(getattr(ev, "self_cpu_time_total", 0.0))
        cpu_self_ms_total += ct / 1000.0
        dev_self_ms_total += dt / 1000.0
        rows.append(
            SummaryRow(
                key=ev.key,
                count=ev.count,
                self_cpu_ms=round(ct / 1000.0, 3),
                self_device_ms=round(dt / 1000.0, 3),
            )
        )
        k = ev.key.lower()
        if any(s.lower() in k for s in sync_keys):
            sync_events += ev.count
        if "memcpy" in k and "htod" in k:
            h2d_ms += dt / 1000.0
        if "memcpy" in k and "dtoh" in k:
            d2h_ms += dt / 1000.0

    summary = {
        "device": args.device,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "steps": args.steps,
        "packed": not args.no_packed,
        "wall_ms_total": round(wall_ms, 3),
        "wall_ms_per_step": round(wall_ms / args.steps, 3),
        "cpu_self_ms_total": round(cpu_self_ms_total, 3),
        "device_self_ms_total": round(dev_self_ms_total, 3),
        "memcpy_h2d_ms_total": round(h2d_ms, 3),
        "memcpy_d2h_ms_total": round(d2h_ms, 3),
        "sync_events": sync_events,
        "top_device_ops": sorted(rows, key=lambda r: r["self_device_ms"], reverse=True)[:12],
        "top_cpu_ops": sorted(rows, key=lambda r: r["self_cpu_ms"], reverse=True)[:12],
        "trace_out": args.trace_out,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
