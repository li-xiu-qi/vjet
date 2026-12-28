#!/usr/bin/env python3
"""Compare dense vector or rerank JSON outputs from VJet without third-party deps."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _unwrap(path: str):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        if "data" in obj:
            return obj["data"]
        if "results" in obj:
            return obj["results"]
    return obj


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


def _pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n == 0:
        return 1.0
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da == 0.0 or db == 0.0:
        return 1.0 if da == db else 0.0
    return num / (da * db)


def _dense_report(ref, cand, args) -> dict:
    if not isinstance(ref, list) or not isinstance(cand, list) or len(ref) != len(cand):
        raise SystemExit(f"row count or type mismatch: ref type={type(ref).__name__} cand type={type(cand).__name__}")
    cosines = []
    max_abs = 0.0
    for ra, ca in zip(ref, cand):
        if not isinstance(ra, list) or not isinstance(ca, list) or len(ra) != len(ca):
            raise SystemExit("vector rows must be numeric lists of equal dimension")
        for x in ra + ca:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise SystemExit("non-finite or non-numeric value found in vectors")
        cosines.append(_cosine(ra, ca))
        for x, y in zip(ra, ca):
            max_abs = max(max_abs, abs(x - y))
    min_cos = min(cosines) if cosines else 1.0
    mean_cos = sum(cosines) / len(cosines) if cosines else 1.0
    ok = min_cos >= args.min_cos
    return {
        "kind": "dense", "rows": len(ref), "min_cos": round(min_cos, 8),
        "mean_cos": round(mean_cos, 8), "max_abs_diff": round(max_abs, 6),
        "threshold_min_cos": args.min_cos, "ok": ok,
    }


def _rerank_report(ref, cand, args) -> dict:
    def scores(rows):
        if not isinstance(rows, list):
            raise SystemExit("rerank input must be a list")
        out = []
        for r in rows:
            if isinstance(r, dict):
                if "score" not in r:
                    raise SystemExit("rerank item missing 'score' key")
                out.append(float(r["score"]))
            else:
                out.append(float(r))
        return out

    rs, cs = scores(ref), scores(cand)
    if not rs or len(rs) != len(cs):
        raise SystemExit("rerank lists must be non-empty and have equal length")
    if any(not math.isfinite(x) for x in rs + cs):
        raise SystemExit("non-finite rerank score found")
    pear = _pearson(rs, cs)
    k = min(5, len(rs))
    top_ref = {i for i, _ in sorted(enumerate(rs), key=lambda p: -p[1])[:k]}
    top_cand = {i for i, _ in sorted(enumerate(cs), key=lambda p: -p[1])[:k]}
    overlap = len(top_ref & top_cand) / k
    ok = pear >= args.min_pearson and overlap >= args.min_top_overlap
    return {
        "kind": "rerank", "rows": len(rs), "pearson": round(pear, 6),
        "top_k": k, "top_overlap": round(overlap, 4),
        "threshold_min_pearson": args.min_pearson, "threshold_min_top_overlap": args.min_top_overlap,
        "ok": ok,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Numerical parity check for dense or rerank JSON outputs.")
    p.add_argument("--ref", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--kind", choices=("dense", "rerank"), default="dense")
    p.add_argument("--min-cos", type=float, default=0.999)
    p.add_argument("--min-pearson", type=float, default=0.98)
    p.add_argument("--min-top-overlap", type=float, default=0.8)
    args = p.parse_args()

    ref, cand = _unwrap(args.ref), _unwrap(args.candidate)
    report = _dense_report(ref, cand, args) if args.kind == "dense" else _rerank_report(ref, cand, args)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
