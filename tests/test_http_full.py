"""Full stdlib-only HTTP contract tests for vjet.server."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vjet.server import MAX_BODY_BYTES, create_server  # noqa: E402


class FakeEngine:
    """Deterministic fake engine recording encode calls and concurrency depth."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.sparse_calls: list[tuple[Any, bool]] = []
        self.colbert_calls: list[tuple[Any, bool, bool]] = []
        self.hybrid_calls: list[tuple[Any, dict[str, Any]]] = []
        self.raise_exception: Exception | None = None
        self.sleep_seconds: float = 0.0
        self.max_active: int = 0
        self._active: int = 0
        self._lock = threading.Lock()
        self.colbert_linear = object()

    def _enter(self) -> None:
        with self._lock:
            self._active += 1
            if self._active > self.max_active:
                self.max_active = self._active

    def _exit(self) -> None:
        with self._lock:
            self._active -= 1

    def _check_injection(self, items: list[str]) -> None:
        if self.raise_exception is not None:
            raise self.raise_exception
        if any(item == "trigger-boom" for item in items):
            raise RuntimeError("boom")

    def encode(self, texts: str | list[str], **kwargs: Any) -> list[list[float]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        self._enter()
        try:
            if self.sleep_seconds > 0:
                time.sleep(self.sleep_seconds)
            self._check_injection(items)
            with self._lock:
                self.calls.append((texts, dict(kwargs)))
            return [[float(len(t)), 1.0] for t in items]
        finally:
            self._exit()

    def encode_sparse(self, texts: str | list[str], query: bool = False) -> list[dict[int, float]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        self.sparse_calls.append((texts, query))
        return [{0: float(len(t))} for t in items]

    def encode_hybrid(
        self, texts: str | list[str], **kwargs: Any
    ) -> dict[str, Any]:
        items = [texts] if isinstance(texts, str) else list(texts)
        self.hybrid_calls.append((texts, dict(kwargs)))
        return {
            "dense": [[float(len(t)), 1.0] for t in items],
            "colbert": [[[float(len(t)), 0.5]] for t in items],
        }

    def encode_colbert(
        self, texts: str | list[str], query: bool = False, normalize: bool = True
    ) -> list[list[list[float]]]:
        items = [texts] if isinstance(texts, str) else list(texts)
        self.colbert_calls.append((texts, query, normalize))
        return [[[float(len(t)), 1.0]] for t in items]


class FakeReranker:
    """Fake reranker exposing rank(query, documents, top_k=None)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int | None]] = []

    def rank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[dict[str, Any]]:
        self.calls.append((query, list(documents), top_k))
        ranked = [
            {"index": idx, "score": float(len(documents) - idx) * 0.25}
            for idx in reversed(range(len(documents)))
        ]
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked


class TEIHttpFullTests(unittest.TestCase):
    """Per-test isolated ThreadingHTTPServer contract tests."""

    default_model_name = "contract-model"

    def setUp(self) -> None:
        self._running: list[tuple[Any, threading.Thread]] = []
        self.engine: FakeEngine | None = None
        self.server: Any = None
        self.port: int = 0
        self._launch(engine=FakeEngine(), default_model=self.default_model_name)

    def tearDown(self) -> None:
        while self._running:
            server, thread = self._running.pop()
            try:
                server.shutdown()
            finally:
                server.server_close()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive(), "server thread did not stop")
        self.server = None
        self.port = 0

    def _launch(self, engine: Any, **server_kwargs: Any) -> Any:
        server = create_server(
            engine=engine, host="127.0.0.1", port=0, **server_kwargs
        )
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        self._running.append((server, thread))
        self.server = server
        self.engine = engine
        self.port = int(server.server_address[1])
        return server

    def _replace_server(self, engine: Any = None, **server_kwargs: Any) -> Any:
        while self._running:
            server, thread = self._running.pop()
            try:
                server.shutdown()
            finally:
                server.server_close()
            thread.join(timeout=5)
        if engine is None:
            engine = FakeEngine()
        server_kwargs.setdefault("default_model", self.default_model_name)
        return self._launch(engine=engine, **server_kwargs)

    def _request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, Any, bytes, dict[str, str]]:
        hdrs = dict(headers or {})
        body: bytes | None = raw_body
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        finally:
            conn.close()
        decoded = None
        if raw:
            decoded = json.loads(raw.decode("utf-8"))
        return status, decoded, raw, resp_headers

    def _post_json(self, path: str, payload: Any) -> tuple[int, Any]:
        status, decoded, _raw, _hdrs = self._request("POST", path, payload=payload)
        return status, decoded

    def test_01_health_returns_200_ok_json(self) -> None:
        status, data, _raw, hdrs = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(data, {"status": "ok"})
        self.assertIn("application/json", hdrs.get("content-type", ""))

        status_q, data_q, _r, _h = self._request("GET", "/health?ready=1")
        self.assertEqual(status_q, 200)
        self.assertEqual(data_q, {"status": "ok"})

    def test_02_models_returns_200_with_data_list(self) -> None:
        status, data, _raw, hdrs = self._request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertIn("application/json", hdrs.get("content-type", ""))
        self.assertIsInstance(data, dict)
        self.assertEqual(data["object"], "list")
        self.assertIsInstance(data["data"], list)
        self.assertEqual(
            data["data"],
            [{"id": self.default_model_name, "object": "model"}],
        )

    def test_03_unknown_routes_return_404_and_server_survives(self) -> None:
        for method, path in (
            ("GET", "/nope"),
            ("POST", "/nope"),
            ("POST", "/health"),
            ("GET", "/v1/embeddings"),
        ):
            with self.subTest(method=method, path=path):
                # Server returns 404 and closes the socket WITHOUT reading any
                # request body on non-whitelisted routes. Sending no body (with
                # Content-Length: 0 and Connection: close) avoids TCP RST races.
                if method == "POST":
                    status, data, _raw, _h = self._request(
                        method,
                        path,
                        raw_body=b"",
                        headers={
                            "Content-Length": "0",
                            "Connection": "close",
                        },
                    )
                else:
                    status, data, _raw, _h = self._request(
                        method, path, headers={"Connection": "close"}
                    )
                self.assertEqual(status, 404)
                self.assertIsInstance(data, dict)
                self.assertEqual(data["error"]["type"], "not_found_error")

        status, health, _r, _h = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

    def test_04_embed_single_string_and_list_shapes(self) -> None:
        assert self.engine is not None
        status, data = self._post_json("/embed", {"inputs": "abc"})
        self.assertEqual(status, 200)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 1)
        self.assertEqual(data, [[3.0, 1.0]])

        status, data = self._post_json("/embed", {"inputs": ["a", "bbb"]})
        self.assertEqual(status, 200)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 2)
        self.assertEqual(data, [[1.0, 1.0], [3.0, 1.0]])

        self.assertEqual(len(self.engine.calls), 2)
        self.assertEqual(self.engine.calls[0][0], "abc")
        self.assertIs(self.engine.calls[0][1]["query"], False)
        self.assertEqual(self.engine.calls[1][0], ["a", "bbb"])
        self.assertIs(self.engine.calls[1][1]["query"], False)

    def test_05_embed_empty_or_invalid_inputs_return_400(self) -> None:
        assert self.engine is not None
        bad_payloads = (
            {"inputs": []},
            {"inputs": ""},
            {},
            {"inputs": [""]},
            {"inputs": ["ok", ""]},
            {"inputs": [1, 2]},
            {"inputs": 123},
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, data = self._post_json("/embed", payload)
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertEqual(self.engine.calls, [])

    def test_06_embed_output_dimension_and_truncate_dim_passthrough(self) -> None:
        assert self.engine is not None
        status, data = self._post_json(
            "/embed", {"inputs": ["hello"], "output_dimension": 5}
        )
        self.assertEqual(status, 200)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 1)
        self.assertEqual(self.engine.calls[-1][1].get("output_dimension"), 5)

        status, _data = self._post_json(
            "/embed", {"inputs": ["hello"], "truncate_dim": 4}
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.engine.calls[-1][1].get("output_dimension"), 4)

    def test_07_embed_dimensions_key_follows_source_contract(self) -> None:
        # In server.py _handle_embed reads output_dimension / truncate_dim,
        # while /v1/embeddings reads dimensions. Verify exact source behavior.
        assert self.engine is not None
        status, data = self._post_json(
            "/embed", {"inputs": ["hello"], "dimensions": 5}
        )
        self.assertEqual(status, 200)
        self.assertIsInstance(data, list)
        self.assertNotIn("output_dimension", self.engine.calls[-1][1])

    def test_08_openai_dimensions_passthrough(self) -> None:
        assert self.engine is not None
        status, _decoded, raw, _h = self._request(
            "POST",
            "/v1/embeddings",
            payload={"input": "hi", "dimensions": 3, "model": "m"},
        )
        self.assertEqual(status, 200)
        decoded = json.loads(raw.decode("utf-8"))
        self.assertEqual(decoded["model"], "m")
        self.assertEqual(len(decoded["data"]), 1)
        self.assertEqual(self.engine.calls[-1][0], "hi")
        self.assertEqual(self.engine.calls[-1][1].get("output_dimension"), 3)

        # Also verify vector truncation when dimensions fits within vector width.
        status, decoded2 = self._post_json(
            "/v1/embeddings", {"input": "hi", "dimensions": 1}
        )
        self.assertEqual(status, 200)
        self.assertEqual(decoded2["data"][0]["embedding"], [2.0])
        self.assertEqual(self.engine.calls[-1][1].get("output_dimension"), 1)

    def test_09_invalid_dimensions_and_output_dimension_return_400(self) -> None:
        assert self.engine is not None
        for bad in (0, -1, "3", 2.5, True):
            with self.subTest(route="/v1/embeddings", dimensions=bad):
                status, data = self._post_json(
                    "/v1/embeddings", {"input": "hi", "dimensions": bad}
                )
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"], "invalid_request_error")

        for key in ("output_dimension", "truncate_dim"):
            for bad in (0, -2, "5", True):
                with self.subTest(route="/embed", key=key, value=bad):
                    status, data = self._post_json(
                        "/embed", {"inputs": "hi", key: bad}
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(
                        data["error"]["type"], "invalid_request_error"
                    )
        self.assertEqual(self.engine.calls, [])

    def test_10_query_boolean_true_and_false_passthrough(self) -> None:
        assert self.engine is not None
        status, _ = self._post_json("/embed", {"inputs": "q", "query": True})
        self.assertEqual(status, 200)
        self.assertIs(self.engine.calls[-1][1]["query"], True)

        status, _ = self._post_json("/embed", {"inputs": "d", "query": False})
        self.assertEqual(status, 200)
        self.assertIs(self.engine.calls[-1][1]["query"], False)

        status, _ = self._post_json(
            "/v1/embeddings", {"input": "q", "query": True}
        )
        self.assertEqual(status, 200)
        self.assertIs(self.engine.calls[-1][1]["query"], True)

    def test_11_query_rejects_non_boolean_strings_and_numbers(self) -> None:
        assert self.engine is not None
        for path, key in (("/embed", "inputs"), ("/v1/embeddings", "input")):
            for bad in ("false", "true", "", 1, 0, 1.0):
                with self.subTest(path=path, query=bad):
                    status, data = self._post_json(
                        path, {key: "hello", "query": bad}
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(
                        data["error"]["type"], "invalid_request_error"
                    )
        self.assertEqual(self.engine.calls, [])

    def test_12_query_null_and_normalize_validation(self) -> None:
        # _opt_bool treats explicit null as missing and returns the default.
        assert self.engine is not None
        status, _ = self._post_json(
            "/embed", {"inputs": "q", "query": None, "normalize": True}
        )
        self.assertEqual(status, 200)
        self.assertIs(self.engine.calls[-1][1]["query"], False)
        self.assertIs(self.engine.calls[-1][1].get("normalize"), True)

        status, data = self._post_json(
            "/embed", {"inputs": "q", "normalize": "yes"}
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["type"], "invalid_request_error")

    def test_13_engine_runtime_error_returns_500_json_no_traceback(self) -> None:
        assert self.engine is not None
        for path, payload in (
            ("/embed", {"inputs": "trigger-boom"}),
            ("/v1/embeddings", {"input": "trigger-boom", "model": "m"}),
        ):
            with self.subTest(path=path):
                status, data, raw, hdrs = self._request(
                    "POST", path, payload=payload
                )
                self.assertEqual(status, 500)
                self.assertIsInstance(data, dict)
                self.assertIn("error", data)
                self.assertIsInstance(data["error"], dict)
                self.assertEqual(data["error"]["type"], "server_error")
                self.assertEqual(data["error"]["message"], "Internal server error")
                self.assertIn("application/json", hdrs.get("content-type", ""))
                self.assertNotIn(b"Traceback", raw)
                self.assertNotIn(b"File ", raw)

        # Attribute-based injection and server recovery.
        self.engine.raise_exception = RuntimeError("boom")
        status, data, _raw, _h = self._request(
            "POST", "/embed", payload={"inputs": "normal"}
        )
        self.assertEqual(status, 500)
        self.assertEqual(data["error"]["type"], "server_error")
        self.engine.raise_exception = None

        status, health, _r, _h = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health, {"status": "ok"})

    def test_14_malformed_json_returns_400_and_server_stays_up(self) -> None:
        for broken in (b"{not json", b'{"inputs":', b'{"inputs": "abc"', b"\xff\xfe"):
            with self.subTest(body=broken):
                status, data, _raw, _h = self._request(
                    "POST", "/embed", raw_body=broken
                )
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"], "invalid_request_error")
                self.assertEqual(data["error"]["message"], "Invalid JSON body")

        status, health, _r, _h = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

    def test_15_non_object_top_level_json_returns_400(self) -> None:
        for raw in (b"[1,2]", b'"str"', b"123", b"null", b"true"):
            with self.subTest(body=raw):
                status, data, _b, _h = self._request(
                    "POST", "/embed", raw_body=raw
                )
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"], "invalid_request_error")
                self.assertEqual(
                    data["error"]["message"], "Request body must be a JSON object"
                )

    def test_16_oversized_and_invalid_content_length_return_400(self) -> None:
        # Source rejects Content-Length > MAX_BODY_BYTES (16 MiB) with HTTP 400
        # before reading the body, and closes the connection.
        status, data, _raw, _h = self._request(
            "POST",
            "/embed",
            raw_body=b"",
            headers={
                "Content-Length": str(MAX_BODY_BYTES + 1),
                "Connection": "close",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertIn("16MB", data["error"]["message"])

        for bad_len in ("-1", "abc"):
            with self.subTest(content_length=bad_len):
                status, data, _r, _h = self._request(
                    "POST",
                    "/embed",
                    raw_body=b"",
                    headers={"Content-Length": bad_len, "Connection": "close"},
                )
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"], "invalid_request_error")

        # Missing Content-Length header -> 400 via low-level http.client API.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest("POST", "/embed")
            conn.putheader("Content-Type", "application/json")
            conn.endheaders()
            resp = conn.getresponse()
            body = resp.read()
            self.assertEqual(resp.status, 400)
            self.assertEqual(
                json.loads(body.decode("utf-8"))["error"]["type"],
                "invalid_request_error",
            )
        finally:
            conn.close()

        status, health, _r, _h = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

    def test_17_serialize_inference_lock_serializes_concurrent_encode(self) -> None:
        engine = FakeEngine()
        engine.sleep_seconds = 0.06
        self._replace_server(
            engine=engine, serialize_inference=True, default_model="ser-model"
        )

        n_workers = 8
        barrier = threading.Barrier(n_workers)
        results: list[Any] = [None] * n_workers

        def worker(idx: int) -> None:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                barrier.wait(timeout=5)
                payload = json.dumps({"inputs": [f"text-{idx}"]}).encode("utf-8")
                conn.request(
                    "POST",
                    "/embed",
                    body=payload,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = resp.read()
                results[idx] = (resp.status, json.loads(body.decode("utf-8")))
            except Exception as exc:  # pragma: no cover - failure diagnostics
                results[idx] = exc
            finally:
                conn.close()

        threads = [
            threading.Thread(target=worker, args=(i,), daemon=True)
            for i in range(n_workers)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            self.assertFalse(t.is_alive(), "worker thread timed out")

        for idx, result in enumerate(results):
            self.assertIsInstance(result, tuple, msg=f"worker {idx}: {result!r}")
            status, body = result
            self.assertEqual(status, 200)
            self.assertIsInstance(body, list)
            self.assertEqual(len(body), 1)

        self.assertEqual(len(engine.calls), n_workers)
        self.assertEqual(engine.max_active, 1)

    def test_18_keep_alive_reuses_identical_socket_over_five_requests(self) -> None:
        assert self.engine is not None
        self.assertEqual(self.server.RequestHandlerClass.protocol_version, "HTTP/1.1")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            first_sock_id: int | None = None
            for i in range(5):
                payload = json.dumps({"inputs": f"keep-{i}"}).encode("utf-8")
                conn.request(
                    "POST",
                    "/embed",
                    body=payload,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.version, 11)
                self.assertNotEqual(resp.getheader("Connection"), "close")
                self.assertIsNotNone(conn.sock)
                assert conn.sock is not None
                if first_sock_id is None:
                    first_sock_id = id(conn.sock)
                self.assertEqual(id(conn.sock), first_sock_id)
                decoded = json.loads(body.decode("utf-8"))
                self.assertEqual(decoded, [[float(len(f"keep-{i}")), 1.0]])
            self.assertEqual(len(self.engine.calls), 5)
        finally:
            conn.close()

    def test_19_rerank_success_top_n_documents_alias_and_return_text(self) -> None:
        reranker = FakeReranker()
        self._replace_server(engine=FakeEngine(), reranker=reranker)

        status, data = self._post_json(
            "/rerank",
            {
                "query": "q",
                "texts": ["d0", "d1", "d2"],
                "top_n": 2,
                "return_text": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 2)
        self.assertEqual([item["index"] for item in data], [2, 1])
        self.assertEqual([item["score"] for item in data], [0.25, 0.5])
        self.assertEqual([item["text"] for item in data], ["d2", "d1"])
        self.assertEqual(reranker.calls[-1], ("q", ["d0", "d1", "d2"], 2))

        # documents alias with top_n omitted calls rank(query, texts).
        status, data = self._post_json(
            "/rerank", {"query": "q2", "documents": ["a", "b"]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(data), 2)
        self.assertEqual(reranker.calls[-1], ("q2", ["a", "b"], None))
        self.assertNotIn("text", data[0])

        # Empty texts and top_n == 0 short-circuit to empty list with 200.
        status, data = self._post_json(
            "/rerank", {"query": "q", "texts": [], "top_n": 3}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, [])
        status, data = self._post_json(
            "/rerank", {"query": "q", "texts": ["a"], "top_n": 0}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, [])

    def test_20_rerank_missing_fields_and_unavailable_reranker_return_400(self) -> None:
        reranker = FakeReranker()
        self._replace_server(engine=FakeEngine(), reranker=reranker)

        bad_payloads = (
            {},
            {"texts": ["a"]},
            {"query": "", "texts": ["a"]},
            {"query": 123, "texts": ["a"]},
            {"query": "q"},
            {"query": "q", "texts": "not-a-list"},
            {"query": "q", "texts": [1]},
            {"query": "q", "texts": ["a"], "top_n": -1},
            {"query": "q", "texts": ["a"], "top_n": True},
            {"query": "q", "texts": ["a"], "return_text": "yes"},
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, data = self._post_json("/rerank", payload)
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertEqual(reranker.calls, [])

        # Without server reranker and without engine.reranker/rerank -> ValueError -> 400.
        plain_engine = FakeEngine()
        self._replace_server(engine=plain_engine, reranker=None)
        status, data = self._post_json(
            "/rerank", {"query": "q", "texts": ["doc1", "doc2"]}
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["type"], "invalid_request_error")
        self.assertEqual(data["error"]["message"], "reranking not available")

    def test_21_openai_embeddings_response_structure_and_model_defaults(self) -> None:
        assert self.engine is not None
        status, data = self._post_json(
            "/v1/embeddings", {"input": ["aa", "b"]}
        )
        self.assertEqual(status, 200)
        self.assertIsInstance(data, dict)
        self.assertEqual(data["object"], "list")
        self.assertEqual(data["model"], self.default_model_name)
        self.assertIsInstance(data["data"], list)
        self.assertEqual(len(data["data"]), 2)
        self.assertEqual([item["index"] for item in data["data"]], [0, 1])
        self.assertEqual(
            [item["embedding"] for item in data["data"]],
            [[2.0, 1.0], [1.0, 1.0]],
        )
        for item in data["data"]:
            self.assertEqual(item["object"], "embedding")

        status, data = self._post_json(
            "/v1/embeddings", {"input": "solo", "model": "custom-model"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["model"], "custom-model")
        self.assertEqual(len(data["data"]), 1)
        self.assertEqual(data["data"][0]["index"], 0)
        self.assertEqual(data["data"][0]["embedding"], [4.0, 1.0])

        for bad_payload in (
            {"input": []},
            {"input": ""},
            {},
            {"input": "ok", "model": ""},
            {"input": "ok", "encoding_format": "xml"},
            {"input": "ok", "query": "true"},
        ):
            with self.subTest(payload=bad_payload):
                status, err = self._post_json("/v1/embeddings", bad_payload)
                self.assertEqual(status, 400)
                self.assertEqual(err["error"]["type"], "invalid_request_error")

    def test_22_colbert_sparse_and_multi_vector_routes(self) -> None:
        assert self.engine is not None
        status, data = self._post_json(
            "/embed", {"inputs": ["ab", "c"], "colbert": True, "query": True}
        )
        self.assertEqual(status, 200)
        self.assertIsInstance(data, dict)
        self.assertIn("dense", data)
        self.assertIn("colbert", data)
        self.assertEqual(len(data["dense"]), 2)
        self.assertEqual(self.engine.hybrid_calls[-1][1].get("query"), True)
        self.assertIs(self.engine.hybrid_calls[-1][1].get("colbert"), True)

        status, data = self._post_json(
            "/embed", {"inputs": "abc", "multi_vector": True, "query": True}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, [[[3.0, 1.0]]])
        self.assertEqual(self.engine.colbert_calls[-1], ("abc", True, True))

        status, data = self._post_json(
            "/embed", {"inputs": ["ab", "c"], "sparse": True}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, [{"0": 2.0}, {"0": 1.0}])

    def test_23_v1_rerank_alias_and_info_metrics(self) -> None:
        self._replace_server(engine=FakeEngine(), reranker=FakeReranker())
        status, data = self._post_json(
            "/v1/rerank",
            {"query": "q", "documents": ["a", "b"], "top_n": 1, "return_documents": True},
        )
        self.assertEqual(status, 200)
        self.assertIn("results", data)
        self.assertEqual(len(data["results"]), 1)
        self.assertIn("relevance_score", data["results"][0])
        self.assertIn("document", data["results"][0])

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/info")
            r = conn.getresponse()
            info = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(info["status"], "ok")
            self.assertIn("dense", info["capabilities"])
            self.assertIn("rerank", info["capabilities"])

            conn.request("GET", "/metrics")
            r = conn.getresponse()
            metrics = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertGreaterEqual(metrics["requests_total"], 2)
            self.assertIn("latency_p50_ms", metrics)
        finally:
            conn.close()

    def test_24_api_key_auth_cors_request_id_and_backpressure_429(self) -> None:
        srv = create_server(
            engine=FakeEngine(),
            host="127.0.0.1",
            port=0,
            default_model="auth-model",
            api_key="sk-secret-123",
            cors_origins=["*"],
            max_queue=1,
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def _req(method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    c.request(method, path, body=body, headers=headers or {})
                    resp = c.getresponse()
                    raw = resp.read()
                    return resp.status, dict(resp.getheaders()), raw
                finally:
                    c.close()

            st, hdrs, _ = _req("GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "*")

            st, hdrs, _ = _req("OPTIONS", "/v1/embeddings", headers={"Origin": "http://localhost:3000"})
            self.assertEqual(st, 204)
            self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "*")

            body = json.dumps({"input": ["hi"]}).encode()
            st, _, raw = _req("POST", "/v1/embeddings", body=body, headers={"Content-Type": "application/json"})
            self.assertEqual(st, 401)
            self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")

            st, hdrs, raw = _req(
                "POST",
                "/v1/embeddings",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer sk-secret-123",
                    "X-Request-Id": "req-abc-999",
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("X-Request-Id"), "req-abc-999")
            self.assertEqual(len(json.loads(raw)["data"]), 1)

            srv._in_flight = 1
            try:
                st, _, raw = _req(
                    "POST",
                    "/v1/embeddings",
                    body=body,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer sk-secret-123"},
                )
                self.assertEqual(st, 429)
                self.assertEqual(json.loads(raw)["error"]["type"], "rate_limit_error")
            finally:
                srv._in_flight = 0
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
