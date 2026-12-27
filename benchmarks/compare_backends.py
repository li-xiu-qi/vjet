"""Reproducible benchmark comparing embedding backends on identical corpora.

Compares Hugging Face padded inference, Sentence-Transformers (optional), and
vjet (padded and packed variable-length) in one process, and optionally
benchmarks HTTP endpoints (such as a local TEI server or our own HTTP server) with
the same persistent-connection client.

Usage (GPU machine):
    python benchmarks/compare_backends.py \
        --model BAAI/bge-m3 --max-length 512 \
        --corpus-file corpus.json \
        --backends hf,ours_packed,ours_padded \
        --http-endpoint tei=http://127.0.0.1:8080/embed

``--corpus-file`` may be a JSON list of strings or a JSON object with a ``pool`` list.
All backends are executed strictly sequentially to avoid GPU contention.
"""

from __future__ import annotations

import argparse
import gc
import http.client
import json
import statistics
import time
from typing import Any, Callable
from urllib.parse import urlparse

import torch


def load_texts(path: str, n_large: int) -> tuple[list[str], list[str]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pool = data["pool"] if isinstance(data, dict) and "pool" in data else data
    pool = [str(t) for t in pool if str(t).strip()]
    large = [pool[i % len(pool)] for i in range(n_large)]
    small_pool = pool[: max(512, min(len(pool), 1024))]
    return large, small_pool


def make_http_caller(url: str) -> Callable[[list[str]], list[list[float]]]:
    parsed = urlparse(url)
    host, port = parsed.hostname, parsed.port or 80
    path = parsed.path or "/embed"
    conn_holder: dict[str, Any] = {"conn": None}

    def call(texts: list[str]) -> list[list[float]]:
        body = json.dumps({"inputs": texts}).encode("utf-8")
        if conn_holder["conn"] is None:
            conn_holder["conn"] = http.client.HTTPConnection(host, port, timeout=120)
        conn = conn_holder["conn"]
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {payload}")
        if isinstance(payload, dict) and "data" in payload:
            rows = sorted(payload["data"], key=lambda d: d["index"])
            return [r["embedding"] for r in rows]
        return payload

    return call


def bench_callable(
    name: str,
    fn: Callable[[list[str]], Any],
    to_float_lists: Callable[[Any], list[list[float]]],
    ref_for_n: Callable[[int], list[list[float]]] | None,
    large_texts: list[str],
    small_pool: list[str],
    *,
    online_reps: int = 6,
    bulk_reps: int = 3,
) -> dict[str, Any]:
    result: dict[str, Any] = {"backend": name}

    # Online latency on small batches
    online: dict[str, Any] = {}
    ref_small = ref_for_n(len(small_pool)) if ref_for_n is not None else None
    for n in (1, 32, 256):
        batch = small_pool[:n]
        times = []
        last_out = None
        for i in range(-2, online_reps):
            t0 = time.perf_counter()
            last_out = fn(batch)
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 0:
                times.append(round(dt, 3))
        vecs = to_float_lists(last_out)
        online[str(n)] = {"median_ms": round(statistics.median(times), 3), "all_ms": times}
    result["online"] = online

    # Bulk throughput
    torch.cuda.reset_peak_memory_stats()
    bulk_times = []
    last_bulk = None
    for i in range(-1, bulk_reps):
        t0 = time.perf_counter()
        last_bulk = fn(large_texts)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= 0:
            bulk_times.append(dt)
    med_s = statistics.median(bulk_times)
    result["bulk"] = {
        "n": len(large_texts),
        "median_sec": round(med_s, 4),
        "texts_per_sec": round(len(large_texts) / med_s, 1),
        "all_sec": [round(x, 4) for x in bulk_times],
    }
    result["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)

    # Accuracy vs reference
    if ref_small is not None:
        vecs256 = to_float_lists(fn(small_pool[:256]))
        result["min_cos_vs_hf_256"] = round(min_cos(vecs256, ref_small), 7)
    return result


def min_cos(a: list[list[float]], b: list[list[float]]) -> float:
    ta = torch.tensor(a, dtype=torch.float32)
    tb = torch.tensor(b, dtype=torch.float32)
    ta = torch.nn.functional.normalize(ta, p=2, dim=-1)
    tb = torch.nn.functional.normalize(tb, p=2, dim=-1)
    return float((ta * tb).sum(dim=-1).min().item())


def run_inprocess_backends(args: argparse.Namespace) -> list[dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    large_texts, small_pool = load_texts(args.corpus, args.n_large)
    dtype = getattr(torch, args.dtype)
    results: list[dict[str, Any]] = []
    ref_small_256 = None

    backends = args.backends.split(",")
    for backend in backends:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        if backend == "hf":
            tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
            tok.padding_side = "left" if "qwen" in args.model.lower() else "right"
            model = AutoModel.from_pretrained(
                args.model, dtype=dtype, local_files_only=args.local_files_only
            ).to(args.device).eval()

            @torch.inference_mode()
            def hf_call(texts: list[str]):
                enc = tok(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(args.device)
                h = model(**enc).last_hidden_state
                if tok.padding_side == "left":
                    pooled = h[:, -1]
                else:
                    pooled = h[torch.arange(len(texts), device=args.device), enc["attention_mask"].sum(1) - 1] if model.config.model_type == "qwen3" else h[:, 0]
                pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
                return pooled.cpu().tolist()

            # Length-sorted HF padded for fair throughput
            def hf_sorted_call(texts: list[str]):
                order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
                out = [None] * len(texts)
                bs = 64
                for s in range(0, len(order), bs):
                    idxs = order[s:s + bs]
                    vecs = hf_call([texts[i] for i in idxs])
                    for i, v in zip(idxs, vecs):
                        out[i] = v
                return out

            ref_small_256 = hf_sorted_call(small_pool[:256])
            results.append(bench_callable("hf_padded_sorted", hf_sorted_call, lambda x: x, {}, lambda _: ref_small_256, large_texts, small_pool))
            del model
        elif backend == "st":
            from sentence_transformers import SentenceTransformer

            st_model = SentenceTransformer(args.model, device=args.device, model_kwargs={"dtype": dtype}, local_files_only=args.local_files_only)
            st_model.max_seq_length = args.max_length
            results.append(bench_callable("sentence_transformers", lambda t: st_model.encode(t, batch_size=64, normalize_embeddings=True, show_progress_bar=False).tolist(), lambda x: x, {}, (lambda _: ref_small_256) if ref_small_256 else None, large_texts, small_pool))
            del st_model
        elif backend in ("ours_packed", "ours_padded"):
            from vjet import EmbeddingEngine

            eng = EmbeddingEngine(
                args.model, device=args.device, dtype=args.dtype,
                max_length=args.max_length, local_files_only=args.local_files_only,
                sparse_weight_path=args.sparse_weight_path,
            )
            use_packed = backend == "ours_packed"
            results.append(bench_callable(backend, lambda t: eng.encode(t, batch_size=64 if not use_packed else 256, use_packed=use_packed), lambda x: x, {}, (lambda _: ref_small_256) if ref_small_256 else None, large_texts, small_pool))
            if ref_small_256 is None:
                ref_small_256 = eng.encode(small_pool[:256], use_packed=False)
            eng.close()
        else:
            raise ValueError(f"Unknown backend: {backend}")
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--n-large", type=int, default=2048)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--sparse-weight-path", default=None)
    p.add_argument("--backends", default="hf,ours_packed,ours_padded")
    p.add_argument("--http-endpoint", action="append", default=[], help="name=http://host:port/embed")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    all_results = run_inprocess_backends(args)

    for spec in args.http_endpoint:
        name, url = spec.split("=", 1)
        caller = make_http_caller(url)
        # HTTP returns nested lists or hybrid dict depending on payload; standard /embed returns list
        def fn(texts: list[str], c=caller):
            return c(texts)
        all_results.append(bench_callable(name, fn, lambda x: x, {}, None, *load_texts(args.corpus, args.n_large)))

    print(json.dumps(all_results, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
