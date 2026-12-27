"""Lightweight, thread-safe stdlib HTTP client for the embedding server."""

from __future__ import annotations

import http.client
import json
import os
import threading
import urllib.parse
from typing import Any

__all__ = ["EmbeddingClient"]


class EmbeddingClient:
    """Synchronous HTTP/1.1 client with per-thread persistent connections.

    Optional Bearer auth comes from ``api_key`` or the ``VJET_API_KEY`` environment variable.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        default_model: str = "default",
        api_key: str | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("base_url must be a non-empty HTTP(S) URL")
        try:
            parts = urllib.parse.urlsplit(base_url)
            scheme = parts.scheme.lower()
            host = parts.hostname
            port = parts.port
        except ValueError as exc:
            raise ValueError(f"invalid base_url: {base_url!r}") from exc

        if scheme not in ("http", "https") or not host:
            raise ValueError("base_url must have http/https scheme and a hostname")
        try:
            invalid_timeout = timeout <= 0
        except TypeError as exc:
            raise ValueError("timeout must be positive") from exc
        if invalid_timeout:
            raise ValueError("timeout must be positive")

        self.base_url = base_url.rstrip("/")
        self.host = host
        self.port = port if port is not None else (80 if scheme == "http" else 443)
        self.base_path = parts.path.rstrip("/")
        self.timeout = timeout
        self.default_model = default_model
        self.api_key = api_key or os.environ.get("VJET_API_KEY") or None

        self._is_https = scheme == "https"
        self._local = threading.local()
        self._connections: list[http.client.HTTPConnection] = []
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> "EmbeddingClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _new_connection(self) -> http.client.HTTPConnection:
        if self._is_https:
            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _get_connection(self) -> http.client.HTTPConnection:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        conn = getattr(self._local, "connection", None)
        if conn is not None:
            return conn
        conn = self._new_connection()
        with self._lock:
            if self._closed:
                try:
                    conn.close()
                except Exception:
                    pass
                raise RuntimeError("EmbeddingClient is closed")
            self._connections.append(conn)
        self._local.connection = conn
        return conn

    def _discard_connection(self, conn: http.client.HTTPConnection | None) -> None:
        if conn is None:
            return
        if getattr(self._local, "connection", None) is conn:
            self._local.connection = None
        with self._lock:
            try:
                self._connections.remove(conn)
            except ValueError:
                pass
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            connections = list(self._connections)
            self._connections.clear()
            self._local.connection = None
        for conn in connections:
            try:
                conn.close()
            except Exception:
                pass

    def _request(
        self,
        method: str,
        suffix: str,
        body: dict[str, Any] | None = None,
    ) -> Any:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")

        path = self.base_path + suffix
        encoded_body = None
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if body is not None:
            encoded_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        response_body = b""
        status = 0
        for attempt in range(2):
            conn: http.client.HTTPConnection | None = None
            try:
                conn = self._get_connection()
                conn.request(method, path, body=encoded_body, headers=headers)
                response = conn.getresponse()
                response_body = response.read()
                status = response.status
                break
            except (OSError, http.client.HTTPException):
                self._discard_connection(conn)
                if attempt == 1:
                    raise
        else:  # pragma: no cover - loop always breaks or raises
            raise RuntimeError("request failed")

        text = response_body.decode("utf-8", errors="replace")
        if status < 200 or status >= 300:
            message: Any = text[:200]
            try:
                payload = json.loads(text)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                message = payload["error"].get("message", "")
            raise RuntimeError(f"HTTP {status}: {message}")

        return json.loads(text)

    @staticmethod
    def _validate_texts(texts: Any) -> None:
        if isinstance(texts, str):
            if texts:
                return
            raise ValueError("texts must not be empty")
        if isinstance(texts, (list, tuple)) and texts:
            if all(isinstance(item, str) and item for item in texts):
                return
        raise ValueError("texts must be a non-empty string or sequence of non-empty strings")

    def encode(
        self,
        texts: Any,
        *,
        query: Any = False,
        normalize: Any = None,
        output_dimension: Any = None,
        model: str | None = None,
        openai: bool = False,
    ) -> Any:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        self._validate_texts(texts)

        if openai:
            body: dict[str, Any] = {
                "input": texts,
                "model": model or self.default_model,
                "query": query,
            }
            if output_dimension is not None:
                body["dimensions"] = output_dimension
            resp = self._request("POST", "/v1/embeddings", body)
            return [
                item["embedding"]
                for item in sorted(resp["data"], key=lambda d: d["index"])
            ]

        body = {"inputs": texts, "query": query}
        if normalize is not None:
            body["normalize"] = normalize
        if output_dimension is not None:
            body["output_dimension"] = output_dimension
        return self._request("POST", "/embed", body)

    def encode_sparse(self, texts: Any, *, query: bool = False) -> Any:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        self._validate_texts(texts)
        body = {"inputs": texts, "query": query, "sparse": True}
        return self._request("POST", "/embed", body)

    def encode_colbert(self, texts: Any, *, query: bool = False) -> Any:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        self._validate_texts(texts)
        body = {"inputs": texts, "query": query, "multi_vector": True}
        return self._request("POST", "/embed", body)

    def rerank(
        self,
        query: str,
        documents: Any,
        *,
        top_k: int | None = None,
        return_text: bool = False,
    ) -> Any:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")
        if not isinstance(documents, (list, tuple)) or not all(
            isinstance(text, str) for text in documents
        ):
            raise ValueError("documents must be a list or tuple of strings")
        if not documents:
            return []
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0
        ):
            raise ValueError("top_k must be a non-negative integer or None")

        body: dict[str, Any] = {
            "query": query,
            "texts": list(documents),
            "return_text": return_text,
        }
        if top_k is not None:
            body["top_n"] = top_k
        return self._request("POST", "/rerank", body)

    def health(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        return self._request("GET", "/health")

    def models(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("EmbeddingClient is closed")
        return self._request("GET", "/v1/models")
