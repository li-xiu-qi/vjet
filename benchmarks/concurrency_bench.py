#!/usr/bin/env python3
"""Closed-loop concurrent HTTP benchmark for TEI and OpenAI embedding endpoints."""

import argparse
import http.client
import json
import sys
import threading
import time
import urllib.parse

DEFAULT_TEXTS = ["hello world", "embedding benchmark", "向量测试文本"]


def percentile(values, q: float) -> float:
    """Return the linearly interpolated q-quantile (0 <= q <= 1) of values."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0.0, 1.0], got {q!r}")
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        raise ValueError("values must not be empty")
    if n == 1:
        return float(vals[0])
    num, den = float(q).as_integer_ratio()
    lo, rem = divmod(num * (n - 1), den)
    hi = min(lo + 1, n - 1)
    return float((vals[lo] * (den - rem) + vals[hi] * rem) / den)


def _is_int_at_least(value, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def run_benchmark(
    url: str,
    *,
    endpoint: str | None = None,
    api_mode: str = "tei",
    model: str | None = None,
    texts: list[str] | None = None,
    concurrency_levels: tuple[int, ...] | list[int] = (1, 8, 32),
    requests_per_level: int = 100,
    warmup: int = 5,
    query: bool = False,
    timeout: float = 30.0,
    extra_body: dict | None = None,
) -> dict:
    if api_mode not in ("tei", "openai"):
        raise ValueError(f"api_mode must be 'tei' or 'openai', got {api_mode!r}")
    if not _is_int_at_least(requests_per_level, 1):
        raise ValueError("requests_per_level must be an integer >= 1")
    for level in concurrency_levels:
        if not _is_int_at_least(level, 1):
            raise ValueError("each concurrency level must be an integer >= 1")
    if not _is_int_at_least(warmup, 0):
        raise ValueError("warmup must be an integer >= 0")

    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"url must include a host: {url!r}")
    port = parsed.port
    base_path_prefix = parsed.path.rstrip("/")
    if endpoint is None:
        endpoint = "/v1/embeddings" if api_mode == "openai" else "/embed"
    if not endpoint.startswith("/"):
        endpoint = "/" + endpoint
    resolved_endpoint = base_path_prefix + endpoint

    selected_texts = list(texts) if texts else list(DEFAULT_TEXTS)
    payloads = []
    headers = {"Content-Type": "application/json"}
    for text in selected_texts:
        if api_mode == "tei":
            body = {"inputs": [text]}
            if query:
                body["query"] = True
        else:
            body = {"input": text, "model": model or "default"}
        if extra_body:
            body.update(extra_body)
        payloads.append(json.dumps(body, ensure_ascii=False).encode("utf-8"))

    def attempt(conn, payload):
        t_start = time.perf_counter()
        ok = False
        should_close = False
        try:
            if conn is None:
                conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request("POST", resolved_endpoint, body=payload, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            if resp.will_close:
                should_close = True
            if 200 <= resp.status <= 299:
                try:
                    json.loads(data)
                    ok = True
                except (ValueError, TypeError, UnicodeDecodeError):
                    ok = False
        except Exception:
            ok = False
            should_close = True
        t_end = time.perf_counter()
        if should_close and conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            conn = None
        return conn, t_start, t_end, ok, (t_end - t_start) * 1000.0

    warmup_ok = 0
    warm_conn = None
    try:
        for i in range(warmup):
            warm_conn, _, _, ok, _ = attempt(warm_conn, payloads[i % len(payloads)])
            if ok:
                warmup_ok += 1
    finally:
        if warm_conn is not None:
            try:
                warm_conn.close()
            except Exception:
                pass

    if warmup > 0 and warmup_ok == 0:
        raise RuntimeError(f"all {warmup} warmup requests failed for {url}")

    levels_summary = []
    for concurrency in concurrency_levels:
        results = [None] * requests_per_level
        counter_lock = threading.Lock()
        state = {"next_idx": 0}

        def worker():
            conn = None
            try:
                while True:
                    with counter_lock:
                        idx = state["next_idx"]
                        if idx >= requests_per_level:
                            return
                        state["next_idx"] = idx + 1
                    conn, t_start, t_end, ok, dt_ms = attempt(
                        conn, payloads[idx % len(payloads)]
                    )
                    results[idx] = (t_start, t_end, ok, dt_ms)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        threads = [threading.Thread(target=worker) for _ in range(concurrency)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        starts = [r[0] for r in results]
        ends = [r[1] for r in results]
        ok_latencies = [r[3] for r in results if r[2]]
        ok_count = len(ok_latencies)
        err_count = requests_per_level - ok_count
        elapsed_sec = max(ends) - min(starts)
        denom = elapsed_sec if elapsed_sec > 0 else 1e-9

        if ok_count:
            latency_ms = {
                "min": round(min(ok_latencies), 3),
                "p50": round(percentile(ok_latencies, 0.5), 3),
                "p95": round(percentile(ok_latencies, 0.95), 3),
                "p99": round(percentile(ok_latencies, 0.99), 3),
                "max": round(max(ok_latencies), 3),
                "mean": round(sum(ok_latencies) / ok_count, 3),
            }
        else:
            latency_ms = {
                "min": 0.0,
                "p50": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "max": 0.0,
                "mean": 0.0,
            }

        level_summary = {
            "concurrency": concurrency,
            "requests": requests_per_level,
            "ok": ok_count,
            "errors": err_count,
            "error_rate": round(err_count / requests_per_level, 6),
            "elapsed_sec": round(elapsed_sec, 6),
            "requests_per_sec": round(requests_per_level / denom, 3),
            "texts_per_sec": round(ok_count / denom, 3),
            "latency_ms": latency_ms,
        }
        levels_summary.append(level_summary)
        print(
            f"[concurrency={concurrency}] ok={ok_count} errors={err_count} "
            f"rps={level_summary['requests_per_sec']} p50_ms={latency_ms['p50']}",
            file=sys.stderr,
        )

    return {
        "url": url.rstrip("/"),
        "endpoint": resolved_endpoint,
        "api_mode": api_mode,
        "levels": levels_summary,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--api-mode", choices=["tei", "openai"], default="tei")
    parser.add_argument("--model", default=None)
    parser.add_argument("--texts", default=None)
    parser.add_argument("--concurrency", default="1,8,32")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    texts = args.texts.split(",") if args.texts is not None else None
    try:
        concurrency_levels = [int(part.strip()) for part in args.concurrency.split(",")]
        summary = run_benchmark(
            args.url,
            endpoint=args.endpoint,
            api_mode=args.api_mode,
            model=args.model,
            texts=texts,
            concurrency_levels=concurrency_levels,
            requests_per_level=args.requests,
            warmup=args.warmup,
            query=args.query,
            timeout=args.timeout,
        )
    except RuntimeError as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 1

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print("RESULT_JSON:" + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
