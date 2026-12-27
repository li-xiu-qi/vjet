# HTTP API Guide

`vjet serve` runs a stdlib `ThreadingHTTPServer` (`src/vjet/server.py`) over HTTP/1.1 keep-alive. It needs no FastAPI, uvicorn, Go, or C++ extension — only optional `orjson` (`pip install -e ".[torch,http]"`) for faster NumPy JSON serialization.

## Starting the server

```bash
# GPU server (PyTorch packed varlen + optional reranker)
vjet serve --model /path/to/bge-m3 --host 0.0.0.0 --port 8000 \
  --rerank-model /path/to/bge-reranker-v2-m3 \
  --api-key "sk-my-secret" --cors-origins "*" --max-queue 128 --access-log

# Lightweight CPU ONNX server (zero PyTorch runtime)
pip install -e ".[onnx,http]"
vjet serve --model ./bge-small-onnx --backend onnx --device cpu --port 8000
```

- `--api-key` falls back to environment variable `VJET_API_KEY` when omitted.
- `--max-queue` (default `128`, `0` disables) limits **concurrent in-flight POST requests** (requests currently executing inference, counted under a lock, not a FIFO queue of queued-but-idle items). When full, new POST requests immediately receive `429 rate_limit_error` and the connection is closed cleanly.
- `--local-files-only` disables contacting Hugging Face (recommended for offline deployments).

## Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Exempt | Liveness `{"status": "ok"}` |
| `GET` | `/info` | Bearer (if set) | Metadata: `model`, `capabilities`, `device`, `backend`, `in_flight`, `max_queue` |
| `GET` | `/metrics` | Bearer (if set) | `requests_total`, `errors_total`, `tokens_total`, `in_flight`, `latency_p50_ms`, `latency_p99_ms` |
| `GET` | `/v1/models` | Bearer (if set) | OpenAI-compatible model list |
| `POST` | `/v1/embeddings` | Bearer (if set) | OpenAI-compatible embeddings |
| `POST` | `/embed` | Bearer (if set) | TEI-compatible dense/sparse/multi-vector embeddings |
| `POST` | `/rerank` | Bearer (if set) | **TEI rerank**: returns bare JSON list |
| `POST` | `/v1/rerank` | Bearer (if set) | **Cohere / Jina rerank**: returns `{"model", "results": [...]}` object |

### OpenAI `/v1/embeddings`

Request fields: `input` (string or non-empty list of non-empty strings), `model` (optional label), `dimensions` (or `output_dimension`), `encoding_format` (`"float"` or `"base64"`), `query` (optional bool).

```json
{
  "object": "list",
  "model": "bge-m3",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.012, -0.034]}],
  "usage": {"prompt_tokens": 3, "total_tokens": 3}
}
```

With `encoding_format="base64"`, `embedding` is a base64 string of little-endian `float32` bytes (compatible with the official OpenAI Python SDK).

### TEI `/embed`

- Default (no flags): returns a JSON array of vectors `[[...], [...]]`.
- `{"inputs": "...", "query": true}` applies query prefix.
- `{"inputs": [...], "sparse": true}` returns sparse token-weight dicts.
- `{"inputs": [...], "multi_vector": true}` or `{"colbert": true}` returns token-level vectors.
- `{"inputs": [...], "sparse_output": true}` returns `[dense_vectors, sparse_weights]`.

### Rerank: `/rerank` vs `/v1/rerank`

Both accept `query` (non-empty string), `texts` or `documents` (list of strings), `top_n` (and `top_k` on `/v1/rerank`), and `return_text`.

**`POST /rerank` (TEI shape)** — `{"query": "q", "texts": ["d0", "d1"], "top_n": 1, "return_text": true}`:

```json
[{"index": 0, "score": 0.92, "text": "d0"}]
```

**`POST /v1/rerank` (Cohere / Jina shape)** — `{"query": "q", "documents": ["d0", "d1"], "top_n": 1, "return_documents": true}`:

```json
{
  "model": "bge-reranker-v2-m3",
  "results": [
    {"index": 0, "relevance_score": 0.92, "document": {"text": "d0"}}
  ]
}
```

- `document` is included when `return_documents` or `return_text` is true; otherwise entries contain only `index` and `relevance_score`.
- Top-k truncation uses `top_n` (or `top_k` on `/v1/rerank` when `top_n` is omitted). `top_n=0` or an empty `texts` list returns an empty result list/object with HTTP 200.

## Auth, errors and shutdown

- When `api_key` is configured, all routes except `/health` (and `OPTIONS` CORS preflight) require `Authorization: Bearer <key>`, compared in constant time via `hmac.compare_digest`. Failed auth closes the TCP connection after responding so unread request bodies never corrupt HTTP/1.1 keep-alive framing.
- Client errors (invalid JSON, missing `inputs`/`input`/`query`, non-boolean flags, unsupported `encoding_format`) return `400` with `{"error": {"message": "<specific validation message>", "type": "invalid_request_error"}}` (`401` auth, `404` unknown path, `429` queue full).
- Internal engine exceptions return `500` with `{"error": {"message": "Internal server error", "type": "server_error"}}`. Full tracebacks are written to server stderr only (never returned in the HTTP body).
- `SIGINT` / `SIGTERM` triggers `server.shutdown()` from a separate thread (avoiding Python `BaseServer` deadlock) to drain in-flight requests cleanly.

## Python `EmbeddingClient` (stdlib, zero dependencies)

VJet ships a synchronous keep-alive HTTP client at `from vjet import EmbeddingClient`. It supports context management and Bearer auth via `api_key` (or the `VJET_API_KEY` environment variable):

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret", timeout=30.0) as client:
    health = client.health()                                # GET /health -> {"status": "ok", ...}
    vecs = client.encode(["hello"], openai=True)            # POST /v1/embeddings -> list[list[float]]
    native = client.encode(["hello"], query=True)           # POST /embed (TEI native format) -> parsed JSON
    sparse = client.encode_sparse(["hello"], query=True)    # POST /embed with sparse=True
    ranked = client.rerank("query", ["doc A", "doc B"], top_k=1, return_text=True)
    # POST /rerank -> [{"index": int, "score": float, "text": str}] when return_text=True
    models = client.models()                                # GET /v1/models
```

`EmbeddingClient` is for VJet's HTTP server (pass `default_model="..."` in the constructor to change the default `model` field sent on `/v1/embeddings`). `client.rerank(query, documents, top_k=..., return_text=...)` uses the same parameter names as `CrossEncoderReranker.rank` / `OnnxReranker.rank`; on the wire it sends the TEI `/rerank` body fields `texts` and `top_n`. It raises `RuntimeError` with the server's error message on non-2xx responses.

## OpenAI Python SDK client

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-my-secret")
resp = client.embeddings.create(model="bge-m3", input=["hello"], dimensions=512)
print(len(resp.data[0].embedding), resp.usage.total_tokens)
```
