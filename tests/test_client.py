"""Unit tests for the stdlib EmbeddingClient against a local HTTP server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vjet.client import EmbeddingClient  # noqa: E402


def _vector(text: str) -> list[float]:
    return [float(len(text)), float(sum(ord(ch) for ch in text) % 101)]


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 64


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def setup(self) -> None:
        super().setup()
        with self.server.state_lock:  # type: ignore[attr-defined]
            self.server.connection_count += 1  # type: ignore[attr-defined]

    def _send_json(
        self, status: int, payload: object, *, silent_close: bool = False
    ) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()
        if silent_close:
            # Deliberately omit Connection: close while closing the TCP socket.
            self.close_connection = True

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": {"message": message, "type": "test_error"}})

    def _route(self) -> str:
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/"):
            return path[len("/api"):]
        return path

    def do_GET(self) -> None:
        state = self.server  # type: ignore[attr-defined]
        with state.state_lock:
            state.request_count += 1
            state.requests.append(("GET", self.path, None))
        route = self._route()
        if route == "/health":
            self._send_json(200, {"status": "ok", "backend": "in-memory"})
        elif route == "/v1/models":
            self._send_json(
                200,
                {"object": "list", "data": [{"id": "server-embed-v1", "object": "model"}]},
            )
        else:
            self._error(404, "missing route " + route)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8"))
        state = self.server  # type: ignore[attr-defined]
        route = self._route()

        with state.state_lock:
            state.request_count += 1
            state.requests.append(
                (
                    "POST",
                    self.path,
                    {
                        "json": body,
                        "content_type": self.headers.get("Content-Type"),
                        "accept": self.headers.get("Accept"),
                    },
                )
            )
            if state.drop_next:
                state.drop_next -= 1
                self.close_connection = True
                self.connection.close()
                return

        if body.get("query") == "TRIGGER400" or body.get("normalize") == "TRIGGER400":
            self._error(400, "bad input detail")
            return
        if body.get("query") == "TRIGGER500" or body.get("normalize") == "TRIGGER500":
            self._error(500, "synthetic backend failure")
            return

        if route == "/v1/embeddings":
            inputs = body["input"]
            texts = [inputs] if isinstance(inputs, str) else list(inputs)
            data = [
                {"object": "embedding", "index": i, "embedding": _vector(text)}
                for i, text in enumerate(texts)
            ]
            data.reverse()
            self._send_json(200, {"object": "list", "model": body["model"], "data": data})
            return

        if route == "/rerank":
            docs = body["texts"]
            rows = [
                {"index": i, "score": float(len(text)) + i, "text": text}
                for i, text in enumerate(docs)
            ]
            if body.get("top_n") is not None:
                rows = rows[: body["top_n"]]
            self._send_json(200, rows)
            return

        if route == "/embed":
            slow = False
            with state.state_lock:
                state.active += 1
                state.max_active = max(state.max_active, state.active)
                slow = state.slow_embed
            try:
                if slow:
                    time.sleep(0.05)
                inputs = body["inputs"]
                texts = [inputs] if isinstance(inputs, str) else list(inputs)
                if body.get("sparse") is True:
                    result = [
                        {"indices": [i + 1, 9], "values": [float(len(text)), 0.25], "text": text}
                        for i, text in enumerate(texts)
                    ]
                elif body.get("multi_vector") is True:
                    result = [[_vector(text), [0.5, -0.25]] for text in texts]
                else:
                    result = [
                        {
                            "index": i,
                            "embedding": _vector(text),
                            "query": body.get("query"),
                            "normalize": body.get("normalize"),
                            "output_dimension": body.get("output_dimension"),
                        }
                        for i, text in enumerate(texts)
                    ]
            finally:
                with state.state_lock:
                    state.active -= 1
            self._send_json(
                200, result, silent_close=state.silent_close  # type: ignore[attr-defined]
            )
            return

        self._error(404, "missing route " + route)


class EmbeddingClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.httpd = _HTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.state_lock = threading.Lock()  # type: ignore[attr-defined]
        self.httpd.request_count = 0  # type: ignore[attr-defined]
        self.httpd.requests = []  # type: ignore[attr-defined]
        self.httpd.connection_count = 0  # type: ignore[attr-defined]
        self.httpd.active = 0  # type: ignore[attr-defined]
        self.httpd.max_active = 0  # type: ignore[attr-defined]
        self.httpd.slow_embed = False  # type: ignore[attr-defined]
        self.httpd.silent_close = False  # type: ignore[attr-defined]
        self.httpd.drop_next = 0  # type: ignore[attr-defined]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()
        self.origin = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.clients: list[EmbeddingClient] = []

    def tearDown(self) -> None:
        for client in self.clients:
            client.close()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)

    def make_client(self, suffix: str = "", **kwargs: object) -> EmbeddingClient:
        client = EmbeddingClient(self.origin + suffix, **kwargs)  # type: ignore[arg-type]
        self.clients.append(client)
        return client

    def request_count(self) -> int:
        with self.httpd.state_lock:  # type: ignore[attr-defined]
            return self.httpd.request_count  # type: ignore[attr-defined]

    def test_constructor_validation_and_parsed_fields(self) -> None:
        for bad in (None, 123, "", "ftp://x", "not-a-url", "http://", "https://", "http:///x"):
            with self.subTest(base_url=bad):
                with self.assertRaises(ValueError):
                    EmbeddingClient(bad)  # type: ignore[arg-type]
        for bad_timeout in (0, -1, -0.5):
            with self.assertRaises(ValueError):
                EmbeddingClient("http://127.0.0.1", timeout=bad_timeout)

        http_client = EmbeddingClient("http://example.test:8080/api/", timeout=2.5)
        self.assertEqual(http_client.host, "example.test")
        self.assertEqual(http_client.port, 8080)
        self.assertEqual(http_client.base_path, "/api")
        self.assertEqual(http_client.base_url, "http://example.test:8080/api")
        http_client.close()

        root_client = EmbeddingClient("HTTP://127.0.0.1:8080/")
        self.assertEqual(root_client.port, 8080)
        self.assertEqual(root_client.base_path, "")
        root_client.close()
        secure_client = EmbeddingClient("https://example.test/root")
        self.assertEqual(secure_client.port, 443)
        self.assertEqual(secure_client.base_path, "/root")
        secure_client.close()

    def test_encode_native_options_and_base_path(self) -> None:
        client = self.make_client("/api/", default_model="default-x")
        self.assertEqual(client.base_path, "/api")
        result = client.encode(
            ["alpha", "beta!"],
            query=True,
            normalize=True,
            output_dimension=2,
        )
        expected = [
            {
                "index": 0,
                "embedding": _vector("alpha"),
                "query": True,
                "normalize": True,
                "output_dimension": 2,
            },
            {
                "index": 1,
                "embedding": _vector("beta!"),
                "query": True,
                "normalize": True,
                "output_dimension": 2,
            },
        ]
        self.assertEqual(result, expected)

        single = client.encode("solo", query=False)
        self.assertEqual(
            single,
            [
                {
                    "index": 0,
                    "embedding": _vector("solo"),
                    "query": False,
                    "normalize": None,
                    "output_dimension": None,
                }
            ],
        )
        with self.httpd.state_lock:  # type: ignore[attr-defined]
            post_requests = [r for r in self.httpd.requests if r[0] == "POST"]  # type: ignore[attr-defined]
        self.assertEqual([r[1] for r in post_requests], ["/api/embed", "/api/embed"])
        self.assertEqual(post_requests[0][2]["content_type"], "application/json")
        self.assertEqual(post_requests[0][2]["accept"], "application/json")
        self.assertEqual(
            post_requests[0][2]["json"],
            {
                "inputs": ["alpha", "beta!"],
                "query": True,
                "normalize": True,
                "output_dimension": 2,
            },
        )
        self.assertNotIn("normalize", post_requests[1][2]["json"])

    def test_encode_openai_sorts_indices_and_models(self) -> None:
        client = self.make_client(default_model="configured-model")
        vectors = client.encode(["one", "three!!", "tw"], openai=True)
        self.assertEqual(vectors, [_vector("one"), _vector("three!!"), _vector("tw")])
        self.assertIsInstance(vectors, list)
        self.assertTrue(all(isinstance(vec, list) for vec in vectors))

        custom = client.encode(("x",), openai=True, model="explicit-model", output_dimension=8)
        self.assertEqual(custom, [_vector("x")])
        body = self.httpd.requests[-1][2]["json"]  # type: ignore[attr-defined]
        self.assertEqual(body["model"], "explicit-model")
        self.assertEqual(body["dimensions"], 8)
        self.assertEqual(body["query"], False)
        self.assertNotIn("output_dimension", body)

    def test_sparse_and_colbert_flags_and_results(self) -> None:
        client = self.make_client()
        sparse = client.encode_sparse(["aa", "b"], query=True)
        self.assertEqual(
            sparse,
            [
                {"indices": [1, 9], "values": [2.0, 0.25], "text": "aa"},
                {"indices": [2, 9], "values": [1.0, 0.25], "text": "b"},
            ],
        )
        colbert = client.encode_colbert(("ab",), query=False)
        self.assertEqual(colbert, [[_vector("ab"), [0.5, -0.25]]])
        bodies = [r[2]["json"] for r in self.httpd.requests if r[0] == "POST"]  # type: ignore[attr-defined]
        self.assertEqual(bodies[0], {"inputs": ["aa", "b"], "query": True, "sparse": True})
        self.assertEqual(bodies[1], {"inputs": ["ab"], "query": False, "multi_vector": True})

    def test_rerank_parameters_and_empty_list_shortcut(self) -> None:
        client = self.make_client()
        before = self.request_count()
        self.assertEqual(client.rerank("q", []), [])
        self.assertEqual(client.rerank("q", ()), [])
        self.assertEqual(self.request_count(), before)

        result = client.rerank(
            "q", documents=("short", "a longer document"), top_k=1, return_text=True
        )
        self.assertEqual(result, [{"index": 0, "score": 5.0, "text": "short"}])
        body = self.httpd.requests[-1][2]["json"]  # type: ignore[attr-defined]
        self.assertEqual(
            body,
            {
                "query": "q",
                "texts": ["short", "a longer document"],
                "return_text": True,
                "top_n": 1,
            },
        )
        no_top = client.rerank("q", ["doc"])
        self.assertEqual(no_top, [{"index": 0, "score": 3.0, "text": "doc"}])
        self.assertNotIn("top_n", self.httpd.requests[-1][2]["json"])  # type: ignore[attr-defined]

    def test_invalid_parameters_raise_without_http_requests(self) -> None:
        client = self.make_client()
        bad_texts = ("", [], (), [123], ["ok", ""], [None], [True], None, b"x", 42)
        before = self.request_count()
        for bad in bad_texts:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    client.encode(bad)
                with self.assertRaises(ValueError):
                    client.encode_sparse(bad)
                with self.assertRaises(ValueError):
                    client.encode_colbert(bad)
                with self.assertRaises(ValueError):
                    client.encode(bad, openai=True)
        for bad_query in ("", None, 7):
            with self.assertRaises(ValueError):
                client.rerank(bad_query, ["doc"])  # type: ignore[arg-type]
        for bad_texts_rerank in ("abc", None, [1], [None]):
            with self.assertRaises(ValueError):
                client.rerank("q", bad_texts_rerank)
        for bad_top_k in (-1, True, False, 1.5, "1"):
            with self.subTest(top_k=bad_top_k):
                with self.assertRaises(ValueError):
                    client.rerank("q", ["doc"], top_k=bad_top_k)  # type: ignore[arg-type]
        self.assertEqual(self.request_count(), before)

    def test_http_400_error_and_no_retry_with_string_triggers(self) -> None:
        client = self.make_client()
        before = self.request_count()
        with self.assertRaises(RuntimeError) as ctx:
            client.encode("hello", query="TRIGGER400")
        self.assertIn("400", str(ctx.exception))
        self.assertIn("bad input detail", str(ctx.exception))
        self.assertEqual(self.request_count() - before, 1)

        with self.assertRaises(RuntimeError) as ctx2:
            client.encode("hello", normalize="TRIGGER400")
        self.assertIn("400", str(ctx2.exception))
        self.assertIn("bad input detail", str(ctx2.exception))
        self.assertEqual(self.request_count() - before, 2)

    def test_http_500_no_retry_and_plain_text_fallback(self) -> None:
        client = self.make_client()
        before = self.request_count()
        with self.assertRaises(RuntimeError) as ctx:
            client.encode("hello", normalize="TRIGGER500")
        self.assertIn("500", str(ctx.exception))
        self.assertIn("synthetic backend failure", str(ctx.exception))
        self.assertEqual(self.request_count() - before, 1)

    def test_health_and_models_return_expected_dicts(self) -> None:
        client = self.make_client("/api")
        health = client.health()
        models = client.models()
        self.assertEqual(health, {"status": "ok", "backend": "in-memory"})
        self.assertEqual(
            models,
            {"object": "list", "data": [{"id": "server-embed-v1", "object": "model"}]},
        )
        paths = [r[1] for r in self.httpd.requests]  # type: ignore[attr-defined]
        self.assertEqual(paths[-2:], ["/api/health", "/api/v1/models"])

    def test_concurrent_requests_are_isolated_and_parallel(self) -> None:
        client = self.make_client(timeout=5.0)
        self.httpd.slow_embed = True  # type: ignore[attr-defined]
        barrier = threading.Barrier(12)

        def worker(i: int) -> object:
            barrier.wait(timeout=5)
            text = f"worker-{i}-unique-text"
            out = client.encode([text], query=(i % 2 == 0), output_dimension=2)
            return i, text, out

        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(worker, i) for i in range(12)]
            results = [future.result(timeout=10) for future in futures]

        for i, text, out in results:
            self.assertEqual(
                out,
                [
                    {
                        "index": 0,
                        "embedding": _vector(text),
                        "query": i % 2 == 0,
                        "normalize": None,
                        "output_dimension": 2,
                    }
                ],
            )
        self.assertGreaterEqual(self.httpd.max_active, 2)  # type: ignore[attr-defined]

    def test_disconnect_during_response_is_retried_once(self) -> None:
        client = self.make_client()
        self.httpd.drop_next = 1  # type: ignore[attr-defined]
        result = client.encode(["recover-me"])
        self.assertEqual(result[0]["embedding"], _vector("recover-me"))  # type: ignore[index]
        self.assertEqual(self.request_count(), 2)

        self.httpd.drop_next = 2  # type: ignore[attr-defined]
        with self.assertRaises(Exception) as ctx:
            client.encode(["cannot-recover"])
        self.assertNotIsInstance(ctx.exception, RuntimeError)
        self.assertEqual(self.request_count(), 4)

    def test_silent_server_close_after_200_recovers_twelve_times(self) -> None:
        client = self.make_client()
        self.httpd.silent_close = True  # type: ignore[attr-defined]
        for i in range(12):
            text = f"sequential-{i}"
            result = client.encode([text], query=(i % 3 == 0))
            self.assertEqual(result[0]["embedding"], _vector(text))  # type: ignore[index]
            self.assertEqual(result[0]["query"], i % 3 == 0)  # type: ignore[index]
            time.sleep(0.025)
        self.assertGreaterEqual(self.httpd.connection_count, 2)  # type: ignore[attr-defined]

    def test_close_is_idempotent_and_closed_client_rejects_requests(self) -> None:
        client = self.make_client()
        self.assertEqual(client.health(), {"status": "ok", "backend": "in-memory"})
        self.assertIsNone(client.close())
        self.assertIsNone(client.close())
        self.assertTrue(client._closed)
        for call in (
            lambda: client.encode("x"),
            lambda: client.encode("x", openai=True),
            lambda: client.encode_sparse("x"),
            lambda: client.encode_colbert("x"),
            lambda: client.rerank("q", ["x"]),
            lambda: client.rerank("q", []),
            lambda: client.health(),
            lambda: client.models(),
        ):
            with self.assertRaises(RuntimeError):
                call()

    def test_bearer_api_key_header_and_env_fallback(self) -> None:
        captured: list[dict] = []

        class _Resp:
            status = 200

            def read(self):
                return b'{"status": "ok"}'

        class _Conn:
            def request(self, method, path, body=None, headers=None):
                captured.append(dict(headers or {}))

            def getresponse(self):
                return _Resp()

            def close(self):
                pass

        client = self.make_client(api_key="sk-secret")
        client._new_connection = lambda: _Conn()  # type: ignore[assignment]
        self.assertEqual(client.health()["status"], "ok")
        self.assertEqual(captured[-1].get("Authorization"), "Bearer sk-secret")

        saved = os.environ.get("VJET_API_KEY")
        os.environ["VJET_API_KEY"] = "sk-env"
        try:
            env_client = self.make_client()
            env_client._new_connection = lambda: _Conn()  # type: ignore[assignment]
            env_client.health()
            self.assertEqual(captured[-1].get("Authorization"), "Bearer sk-env")
        finally:
            if saved is None:
                os.environ.pop("VJET_API_KEY", None)
            else:
                os.environ["VJET_API_KEY"] = saved

    def test_context_manager_closes_on_exit(self) -> None:
        with self.make_client() as client:
            self.assertEqual(client.health()["status"], "ok")  # type: ignore[index]
        self.assertTrue(client._closed)
        with self.assertRaises(RuntimeError):
            client.encode("after-exit")


if __name__ == "__main__":
    unittest.main()
