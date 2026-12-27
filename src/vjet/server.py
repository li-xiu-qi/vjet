"""OpenAI, TEI and Cohere/Jina compatible HTTP server (stdlib + optional orjson)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
from collections import deque
from contextlib import nullcontext
import hmac
import json
import struct
import sys
import threading
import time
import traceback
from typing import Any
import uuid

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

MAX_BODY_BYTES = 16 * 1024 * 1024

__all__ = ["create_server"]


def _is_valid_input(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) > 0
    if isinstance(value, list):
        return len(value) > 0 and all(
            isinstance(item, str) and len(item) > 0 for item in value
        )
    return False


def _to_vectors(raw_vectors: Any) -> list[list[Any]]:
    if hasattr(raw_vectors, "tolist"):
        raw_vectors = raw_vectors.tolist()
    if not isinstance(raw_vectors, (list, tuple)):
        raise ValueError("engine.encode must return an iterable of vectors")
    items = list(raw_vectors)
    if items and isinstance(items[0], (int, float)):
        items = [items]
    vectors: list[list[Any]] = []
    for vec in items:
        converted = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        vectors.append(list(converted))
    return vectors


def _to_nested(raw: Any) -> Any:
    if isinstance(raw, list):
        return [_to_nested(item) for item in raw]
    if isinstance(raw, tuple):
        return [_to_nested(item) for item in raw]
    if isinstance(raw, dict):
        return {k: _to_nested(v) for k, v in raw.items()}
    if hasattr(raw, "tolist"):
        return raw.tolist()
    if isinstance(raw, (int, float, str, bytes)) or raw is None:
        return raw
    return list(raw)


def _error_payload(message: str, error_type: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type}}


def _opt_bool(payload: dict[str, Any], key: str, default: Any = None) -> Any:
    if key not in payload or payload[key] is None:
        return default
    value = payload[key]
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _opt_dim(payload: dict[str, Any], key: str) -> int | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


class _RequestHandler(BaseHTTPRequestHandler):
    """Serve TEI native and OpenAI-compatible embedding and reranking routes."""

    protocol_version = "HTTP/1.1"

    server: "_HTTPServer"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default stderr access logging."""

    def _send_json(self, status: int, payload: Any, request_id: str | None = None) -> None:
        try:
            if _orjson is not None:
                body = _orjson.dumps(
                    payload, option=_orjson.OPT_SERIALIZE_NUMPY | _orjson.OPT_NON_STR_KEYS
                )
            else:
                body = json.dumps(_to_nested(payload), separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if request_id:
                self.send_header("X-Request-Id", request_id)
            self._write_cors_headers()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _write_cors_headers(self) -> None:
        origins = self.server.cors_origins
        if not origins:
            return
        req_origin = self.headers.get("Origin")
        if "*" in origins:
            allow = "*"
        elif req_origin and req_origin in origins:
            allow = req_origin
        else:
            return
        self.send_header("Access-Control-Allow-Origin", allow)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Request-Id")

    def _check_auth(self, path: str) -> tuple[int, Any] | None:
        key = self.server.api_key
        if not key or path == "/health":
            return None
        auth = self.headers.get("Authorization") or ""
        if not auth.startswith("Bearer "):
            return 401, _error_payload("Missing or invalid Authorization header", "authentication_error")
        token = auth[7:].strip()
        if not hmac.compare_digest(token, key):
            return 401, _error_payload("Invalid API key", "authentication_error")
        return None

    def _dispatch(self, method: str, fn: Any) -> tuple[int, Any, str]:
        req_id = self.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
        path = self.path.split("?", 1)[0]
        t0 = time.perf_counter()
        auth_err = self._check_auth(path)
        if auth_err is not None:
            if method == "POST":
                self.close_connection = True
            status, payload = auth_err
            self.server._record_metric(status, (time.perf_counter() - t0) * 1000.0)
            return status, payload, req_id

        # Optional backpressure guard for POST inference endpoints
        acquired = False
        if method == "POST" and self.server.max_queue > 0:
            if not self.server._try_enter_queue():
                self.close_connection = True
                status, payload = 429, _error_payload(
                    "Server busy: request queue limit reached", "rate_limit_error"
                )
                self.server._record_metric(status, (time.perf_counter() - t0) * 1000.0)
                return status, payload, req_id
            acquired = True

        try:
            status, payload = fn()
        except ValueError as exc:
            status, payload = 400, _error_payload(str(exc) or "invalid request", "invalid_request_error")
        except Exception:
            traceback.print_exc(file=sys.stderr)
            status, payload = 500, _error_payload("Internal server error", "server_error")
        finally:
            if acquired:
                self.server._leave_queue()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.server._record_metric(status, elapsed_ms)
        if self.server.access_log:
            print(
                json.dumps(
                    {
                        "request_id": req_id,
                        "method": method,
                        "path": path,
                        "status": status,
                        "latency_ms": round(elapsed_ms, 2),
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
        return status, payload, req_id

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._write_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        status, payload, req_id = self._dispatch("GET", self._handle_get)
        self._send_json(status, payload, request_id=req_id)

    def do_POST(self) -> None:
        status, payload, req_id = self._dispatch("POST", self._handle_post)
        self._send_json(status, payload, request_id=req_id)

    def _handle_get(self) -> tuple[int, Any]:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/info":
            return 200, self.server._health_snapshot()
        if path == "/metrics":
            return 200, self.server._metrics_snapshot()
        if path == "/v1/models":
            return 200, {
                "object": "list",
                "data": [{"id": self.server.default_model, "object": "model"}],
            }
        self.close_connection = True
        return 404, _error_payload("not found", "not_found_error")

    def _handle_post(self) -> tuple[int, Any]:
        path = self.path.split("?", 1)[0]
        if path not in ("/embed", "/v1/embeddings", "/rerank", "/v1/rerank"):
            self.close_connection = True
            return 404, _error_payload("not found", "not_found_error")
        status, payload = self._read_json_object()
        if status != 200:
            return status, payload
        if path == "/embed":
            return self._handle_embed(payload)
        if path == "/v1/embeddings":
            return self._handle_openai_embeddings(payload)
        if path == "/v1/rerank":
            return self._handle_rerank(payload, cohere_format=True)
        return self._handle_rerank(payload)

    def _read_json_object(self) -> tuple[int, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self.close_connection = True
            return 400, _error_payload("Missing Content-Length header")
        try:
            content_length = int(raw_length)
        except ValueError:
            self.close_connection = True
            return 400, _error_payload("Invalid Content-Length header")
        if content_length < 0:
            self.close_connection = True
            return 400, _error_payload("Invalid Content-Length header")
        if content_length > MAX_BODY_BYTES:
            self.close_connection = True
            return 400, _error_payload("Request body exceeds 16MB limit")
        chunks = []
        remaining = content_length
        while remaining > 0:
            chunk = self.rfile.read(remaining)
            if not chunk:
                self.close_connection = True
                return 400, _error_payload("Incomplete request body")
            chunks.append(chunk)
            remaining -= len(chunk)
        try:
            raw_joined = b"".join(chunks)
            parsed = _orjson.loads(raw_joined) if _orjson is not None else json.loads(raw_joined.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return 400, _error_payload("Invalid JSON body")
        if not isinstance(parsed, dict):
            return 400, _error_payload("Request body must be a JSON object")
        return 200, parsed

    def _engine_ctx(self):
        return self.server._engine_lock if self.server._serialize_engine else nullcontext()

    def _handle_embed(self, payload: dict[str, Any]) -> tuple[int, Any]:
        normalize_flag = _opt_bool(payload, "normalize", None)
        query_flag = _opt_bool(payload, "query", False)
        multi_encoder = self.server.multi_encoder

        if "images" in payload:
            images = payload["images"]
            if multi_encoder is None:
                raise ValueError("multimodal encoding is not available")
            if not isinstance(images, list) or not images or not all(
                isinstance(item, str) and item for item in images
            ):
                raise ValueError("images must be a non-empty list of strings")
            with self.server._engine_lock:
                out = multi_encoder.encode_images(
                    images, normalize=normalize_flag if normalize_flag is not None else True
                )
            return 200, _to_nested(out)

        engine = self.server.engine
        if engine is None:
            raise ValueError("embedding engine is not available")
        if "inputs" not in payload or not _is_valid_input(payload["inputs"]):
            raise ValueError("inputs must be a non-empty string or non-empty list of non-empty strings")
        inputs_value = payload["inputs"]

        is_sparse = _opt_bool(payload, "sparse", False)
        is_mv = _opt_bool(payload, "multi_vector", False)
        is_colbert = _opt_bool(payload, "colbert", False)
        is_sparse_out = _opt_bool(payload, "sparse_output", False)

        if is_mv:
            with self.server._engine_lock:
                if multi_encoder is not None:
                    out = multi_encoder.encode_text(
                        inputs_value,
                        normalize=normalize_flag if normalize_flag is not None else True,
                        multi_vector=True,
                    )
                    return 200, _to_nested(out)
                if callable(getattr(engine, "encode_colbert", None)):
                    out = engine.encode_colbert(
                        inputs_value,
                        query=query_flag,
                        normalize=normalize_flag if normalize_flag is not None else True,
                    )
                    return 200, _to_nested(out)
            raise ValueError("multi-vector encoding is not available")

        if is_sparse:
            if not callable(getattr(engine, "encode_sparse", None)):
                raise ValueError("sparse encoding is not available")
            with self._engine_ctx():
                return 200, _to_nested(engine.encode_sparse(inputs_value, query=query_flag))

        if is_colbert:
            if not callable(getattr(engine, "encode_hybrid", None)):
                raise ValueError("colbert encoding is not available")
            with self._engine_ctx():
                out = engine.encode_hybrid(
                    inputs_value, query=query_flag, dense=True, colbert=True, normalize=normalize_flag
                )
            return 200, {"dense": _to_nested(out.get("dense")), "colbert": _to_nested(out.get("colbert"))}

        if is_sparse_out:
            if not callable(getattr(engine, "encode_with_sparse", None)):
                raise ValueError("sparse_output encoding is not available")
            with self._engine_ctx():
                dense_out, sparse_res = engine.encode_with_sparse(inputs_value, query=query_flag)
            return 200, [_to_nested(dense_out), _to_nested(sparse_res)]

        output_dimension = _opt_dim(payload, "output_dimension")
        if output_dimension is None:
            output_dimension = _opt_dim(payload, "truncate_dim")
        encode_kwargs: dict[str, Any] = {}
        if normalize_flag is not None:
            encode_kwargs["normalize"] = normalize_flag
        if output_dimension is not None:
            encode_kwargs["output_dimension"] = output_dimension
        use_fast_np = _orjson is not None and bool(getattr(engine, "_supports_return_tensors", False))
        with self._engine_ctx():
            if use_fast_np:
                return 200, engine.encode(
                    inputs_value, query=query_flag, return_tensors="np", **encode_kwargs
                )
            raw = engine.encode(inputs_value, query=query_flag, **encode_kwargs)
        return 200, _to_vectors(raw)

    def _handle_openai_embeddings(self, payload: dict[str, Any]) -> tuple[int, Any]:
        if "input" not in payload or not _is_valid_input(payload["input"]):
            raise ValueError("input must be a non-empty string or non-empty list of non-empty strings")
        input_value = payload["input"]
        model_value = payload.get("model", self.server.default_model)
        if not isinstance(model_value, str) or not model_value:
            raise ValueError("model must be a non-empty string")
        query_flag = _opt_bool(payload, "query", False)

        enc_fmt = payload.get("encoding_format", "float")
        if enc_fmt is None:
            enc_fmt = "float"
        if enc_fmt not in ("float", "base64"):
            raise ValueError("encoding_format must be 'float' or 'base64'")

        dim_val = _opt_dim(payload, "dimensions")
        if dim_val is None:
            dim_val = _opt_dim(payload, "output_dimension")

        engine = self.server.engine
        if engine is None:
            raise ValueError("embedding engine is not available")
        encode_kwargs: dict[str, Any] = {}
        if dim_val is not None:
            encode_kwargs["output_dimension"] = dim_val
        supports_np = bool(getattr(engine, "_supports_return_tensors", False))
        with self._engine_ctx():
            if supports_np and (_orjson is not None or enc_fmt == "base64"):
                arr = engine.encode(input_value, query=query_flag, return_tensors="np", **encode_kwargs)
                if dim_val is not None:
                    arr = arr[:, :dim_val]
                data = []
                for i in range(len(arr)):
                    if enc_fmt == "base64":
                        emb: Any = base64.b64encode(arr[i].astype("<f4", copy=False).tobytes()).decode("ascii")
                    else:
                        emb = arr[i]
                    data.append({"object": "embedding", "index": i, "embedding": emb})
            else:
                raw_vectors = engine.encode(input_value, query=query_flag, **encode_kwargs)
                vectors = _to_vectors(raw_vectors)
                if dim_val is not None:
                    vectors = [vec[:dim_val] for vec in vectors]
                data = []
                for i, vec in enumerate(vectors):
                    if enc_fmt == "base64":
                        emb = base64.b64encode(struct.pack(f"<{len(vec)}f", *[float(x) for x in vec])).decode("ascii")
                    else:
                        emb = vec
                    data.append({"object": "embedding", "index": i, "embedding": emb})

        response: dict[str, Any] = {
            "object": "list",
            "model": model_value,
            "data": data,
        }
        count_tokens = getattr(engine, "count_tokens", None)
        if callable(count_tokens):
            n = count_tokens(input_value)
            response["usage"] = {"prompt_tokens": n, "total_tokens": n}
            self.server._add_tokens(n)
        return 200, response

    def _handle_rerank(self, payload: dict[str, Any], cohere_format: bool = False) -> tuple[int, Any]:
        query = payload.get("query")
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")
        texts = payload["texts"] if "texts" in payload else payload.get("documents")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("texts must be a list of strings")
        top_n = payload.get("top_n")
        if top_n is None and cohere_format:
            top_n = payload.get("top_k")
        if top_n is not None and (
            not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 0
        ):
            raise ValueError("top_n must be null or a non-negative integer")
        return_text = _opt_bool(payload, "return_text", False) or (
            _opt_bool(payload, "return_documents", False) if cohere_format else False
        )

        engine = self.server.engine
        scorer = self.server.reranker
        if scorer is None and engine is not None:
            scorer = getattr(engine, "reranker", None)
        if scorer is None and engine is not None:
            scorer = getattr(engine, "rerank", None)
        if scorer is None:
            raise ValueError("reranking not available")
        model_value = payload.get("model") or self.server.default_model

        def _wrap(items_out: list[dict[str, Any]]) -> dict[str, Any]:
            results: list[dict[str, Any]] = []
            for it in items_out:
                entry: dict[str, Any] = {"index": it["index"], "relevance_score": it["score"]}
                if return_text and 0 <= it["index"] < len(texts):
                    entry["document"] = {"text": texts[it["index"]]}
                results.append(entry)
            return {"model": model_value, "results": results}

        if top_n == 0 or not texts:
            return (200, _wrap([])) if cohere_format else (200, [])

        rank_method = getattr(scorer, "rank", None)
        items: list[dict[str, Any]] = []
        with self.server._rerank_lock:
            if callable(rank_method):
                ranked = rank_method(query, texts) if top_n is None else rank_method(query, texts, top_k=top_n)
                for entry in ranked:
                    items.append({"index": int(entry["index"]), "score": float(entry["score"])})
            else:
                score_fn = scorer if callable(scorer) else getattr(scorer, "score", None)
                if not callable(score_fn):
                    raise ValueError("reranking not available")
                raw_scores = score_fn(query, texts)
                if hasattr(raw_scores, "tolist"):
                    raw_scores = raw_scores.tolist()
                scores = [float(s) for s in raw_scores]
                paired = sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))
                if top_n is not None:
                    paired = paired[:top_n]
                items = [{"index": i, "score": score} for i, score in paired]

        for item in items:
            if not (0 <= item["index"] < len(texts)):
                raise RuntimeError("Reranker returned out-of-range index")
            if return_text:
                item["text"] = texts[item["index"]]
        if cohere_format:
            return 200, _wrap(items)
        return 200, items


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: Any,
        default_model: str,
        reranker: Any,
        multi_encoder: Any = None,
        serialize_inference: bool | None = None,
        api_key: str | None = None,
        cors_origins: list[str] | None = None,
        max_queue: int = 128,
        access_log: bool = False,
    ) -> None:
        self.engine = engine
        self.default_model = default_model
        self.reranker = reranker
        self.multi_encoder = multi_encoder
        self.api_key = api_key or None
        self.cors_origins = list(cors_origins) if cors_origins else []
        self.max_queue = int(max_queue)
        self.access_log = bool(access_log)
        if serialize_inference is None:
            serialize_inference = not bool(getattr(engine, "thread_safe", False))
        self._serialize_engine = bool(serialize_inference)
        self._engine_lock = threading.RLock()
        self._rerank_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._in_flight = 0
        self._requests_total = 0
        self._errors_total = 0
        self._tokens_total = 0
        self._latencies_ms: deque[float] = deque(maxlen=512)
        super().__init__(server_address, _RequestHandler)

    def _try_enter_queue(self) -> bool:
        with self._stats_lock:
            if self._in_flight >= self.max_queue:
                return False
            self._in_flight += 1
            return True

    def _leave_queue(self) -> None:
        with self._stats_lock:
            self._in_flight = max(0, self._in_flight - 1)

    def _add_tokens(self, count: int) -> None:
        with self._stats_lock:
            self._tokens_total += int(count)

    def _record_metric(self, status: int, elapsed_ms: float) -> None:
        with self._stats_lock:
            self._requests_total += 1
            if status >= 400:
                self._errors_total += 1
            self._latencies_ms.append(float(elapsed_ms))

    def _health_snapshot(self) -> dict[str, Any]:
        caps: list[str] = []
        if self.engine is not None:
            caps.append("dense")
            if getattr(self.engine, "sparse_linear", None) is not None:
                caps.append("sparse")
            if getattr(self.engine, "colbert_linear", None) is not None:
                caps.append("colbert")
        if self.reranker is not None or getattr(self.engine, "reranker", None) is not None:
            caps.append("rerank")
        if self.multi_encoder is not None:
            caps.append("multimodal")
        with self._stats_lock:
            in_flight = self._in_flight
        device = str(getattr(self.engine, "device", None) or getattr(self.engine, "active_providers", "unknown"))
        backend = "onnx" if hasattr(self.engine, "session") else ("packed" if callable(getattr(self.engine, "_supports_packed", None)) and self.engine._supports_packed() else "padded")
        return {
            "status": "ok",
            "model": self.default_model,
            "capabilities": caps,
            "device": device,
            "backend": backend,
            "in_flight": in_flight,
            "max_queue": self.max_queue,
        }

    def _metrics_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            lats = sorted(self._latencies_ms)
            p50 = round(lats[len(lats) // 2], 2) if lats else 0.0
            p99 = round(lats[min(len(lats) - 1, int(len(lats) * 0.99))], 2) if lats else 0.0
            return {
                "requests_total": self._requests_total,
                "errors_total": self._errors_total,
                "tokens_total": self._tokens_total,
                "in_flight": self._in_flight,
                "latency_p50_ms": p50,
                "latency_p99_ms": p99,
            }


def create_server(
    engine: Any = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    default_model: str = "default",
    reranker: Any = None,
    multi_encoder: Any = None,
    serialize_inference: bool | None = None,
    api_key: str | None = None,
    cors_origins: list[str] | None = None,
    max_queue: int = 128,
    access_log: bool = False,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving TEI, OpenAI and Cohere/Jina rerank routes.

    ``max_queue`` caps concurrent in-flight POST inference requests (0 disables).
    """
    server = _HTTPServer(
        (host, port),
        engine,
        default_model,
        reranker,
        multi_encoder,
        serialize_inference,
        api_key=api_key,
        cors_origins=cors_origins,
        max_queue=max_queue,
        access_log=access_log,
    )
    server.daemon_threads = True
    return server
