# HTTP API 指南

`vjet serve` 基于 Python 标准库 `ThreadingHTTPServer`（`src/vjet/server.py`）实现 HTTP/1.1 keep-alive 服务，不需要 FastAPI、uvicorn、Go 或 C++ 扩展；安装可选的 `orjson`（`pip install -e ".[torch,http]"`）可以显著加快 NumPy 数组的 JSON 序列化速度。

## 启动服务

```bash
# GPU 服务（PyTorch packed varlen + 可选重排模型）
vjet serve --model /path/to/bge-m3 --host 0.0.0.0 --port 8000 \
  --rerank-model /path/to/bge-reranker-v2-m3 \
  --api-key "sk-my-secret" --cors-origins "*" --max-queue 128 --access-log

# 纯 CPU ONNX 服务（不依赖 PyTorch）
pip install -e ".[onnx,http]"
vjet serve --model ./bge-small-onnx --backend onnx --device cpu --port 8000
```

- 不传 `--api-key` 时会自动读取环境变量 `VJET_API_KEY`。
- `--max-queue`（默认 `128`，传 `0` 表示不限制）用来限制**正在执行推理的并发 POST 请求数**（加锁计数，不是闲置排队的 FIFO 队列）。超过上限时，新来的 POST 请求会立刻收到 `429 rate_limit_error`，随后服务端关闭该连接。
- `--local-files-only` 用于禁止访问 Hugging Face，适合离线部署环境。

## 接口清单

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| `GET` | `/health` | 免鉴权 | 健康检查，返回 `{"status": "ok"}` |
| `GET` | `/info` | Bearer（如已配置） | 返回模型与服务元数据：`model`、`capabilities`、`device`、`backend`、`in_flight`、`max_queue` |
| `GET` | `/metrics` | Bearer（如已配置） | 返回运行指标：`requests_total`、`errors_total`、`tokens_total`、`in_flight`、`latency_p50_ms`、`latency_p99_ms` |
| `GET` | `/v1/models` | Bearer（如已配置） | OpenAI 兼容的模型列表 |
| `POST` | `/v1/embeddings` | Bearer（如已配置） | OpenAI 兼容的向量接口 |
| `POST` | `/embed` | Bearer（如已配置） | TEI 兼容的稠密 / 稀疏 / 多向量接口 |
| `POST` | `/rerank` | Bearer（如已配置） | **TEI 重排接口**：直接返回 JSON 数组 |
| `POST` | `/v1/rerank` | Bearer（如已配置） | **Cohere / Jina 重排接口**：返回 `{"model", "results": [...]}` 对象 |

### OpenAI `/v1/embeddings`

请求字段：`input`（单个字符串或非空字符串列表）、`model`（可选标签）、`dimensions`（或 `output_dimension`）、`encoding_format`（`"float"` 或 `"base64"`）、`query`（可选布尔值）。

```json
{
  "object": "list",
  "model": "bge-m3",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.012, -0.034]}],
  "usage": {"prompt_tokens": 3, "total_tokens": 3}
}
```

设置 `encoding_format="base64"` 时，`embedding` 字段会返回小端 `float32` 字节的 base64 编码，与 OpenAI 官方 Python SDK 兼容。

### TEI `/embed`

- 默认（不传额外标志）：返回二维向量数组 `[[...], [...]]`。
- `{"inputs": "...", "query": true}`：自动拼接查询前缀。
- `{"inputs": [...], "sparse": true}`：返回稀疏 token 权重字典列表。
- `{"inputs": [...], "multi_vector": true}` 或 `{"colbert": true}`：返回 token 级多向量。
- `{"inputs": [...], "sparse_output": true}`：同时返回 `[dense_vectors, sparse_weights]`。

### 重排接口：`/rerank` 与 `/v1/rerank`

两个接口都接收 `query`（非空字符串）、`texts` 或 `documents`（字符串列表）、`top_n`（`/v1/rerank` 也支持 `top_k`）以及 `return_text`。

**`POST /rerank`（TEI 格式）**：请求 `{"query": "q", "texts": ["d0", "d1"], "top_n": 1, "return_text": true}`

```json
[{"index": 0, "score": 0.92, "text": "d0"}]
```

**`POST /v1/rerank`（Cohere / Jina 格式）**：请求 `{"query": "q", "documents": ["d0", "d1"], "top_n": 1, "return_documents": true}`

```json
{
  "model": "bge-reranker-v2-m3",
  "results": [
    {"index": 0, "relevance_score": 0.92, "document": {"text": "d0"}}
  ]
}
```

- 当 `return_documents` 或 `return_text` 为真时返回 `document`，否则每项只包含 `index` 和 `relevance_score`。
- Top-k 截断以 `top_n` 为准（`/v1/rerank` 未传 `top_n` 时回退读 `top_k`）。当 `top_n=0` 或 `texts` 为空时，返回 HTTP 200 和空列表/空对象。

## 鉴权、错误处理与优雅退出

- 配置 `api_key` 后，除 `/health` 和 `OPTIONS` 预检请求外，其余接口都要求 `Authorization: Bearer <key>`，内部使用 `hmac.compare_digest` 做恒定时间比对。鉴权失败时会直接关闭 TCP 连接，避免未读完的请求体破坏 HTTP/1.1 keep-alive 帧边界。
- 客户端参数错误（非法 JSON、缺少必填字段、非布尔标志、不支持的 `encoding_format`）返回 `400`，响应体为 `{"error": {"message": "<具体原因>", "type": "invalid_request_error"}}`（鉴权失败为 `401`，未知路径为 `404`，并发满载为 `429`）。
- 引擎内部异常统一返回 `500` 和 `{"error": {"message": "Internal server error", "type": "server_error"}}`，完整堆栈只写服务端 stderr，不会返回给客户端。
- 收到 `SIGINT` 或 `SIGTERM` 时，服务端会在独立线程里调用 `server.shutdown()`（避免 Python `BaseServer` 死锁），等正在处理的请求完成后再退出。

## Python `EmbeddingClient`（纯标准库，零依赖）

VJet 自带支持 keep-alive 的同步 HTTP 客户端 `from vjet import EmbeddingClient`，支持 `with` 上下文管理，并可通过 `api_key` 或环境变量 `VJET_API_KEY` 配置鉴权：

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret", timeout=30.0) as client:
    health = client.health()                                # GET /health -> {"status": "ok", ...}
    vecs = client.encode(["你好"], openai=True)             # POST /v1/embeddings -> list[list[float]]
    native = client.encode(["你好"], query=True)            # POST /embed（TEI 原生格式）
    sparse = client.encode_sparse(["你好"], query=True)     # POST /embed，sparse=True
    ranked = client.rerank("查询词", ["文档 A", "文档 B"], top_k=1, return_text=True)
    # POST /rerank -> return_text=True 时返回 [{"index": int, "score": float, "text": str}]
    models = client.models()                                # GET /v1/models
```

`EmbeddingClient` 用于连接 VJet HTTP 服务（初始化时传 `default_model="..."` 可以改 `/v1/embeddings` 的默认 `model` 字段）。`client.rerank(query, documents, top_k=..., return_text=...)` 的参数名与本地 `CrossEncoderReranker.rank` / `OnnxReranker.rank` 保持一致，发往 TEI `/rerank` 时会自动映射成 `texts` 和 `top_n`。非 2xx 响应会抛出带服务端错误信息的 `RuntimeError`。

## OpenAI Python SDK 客户端

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-my-secret")
resp = client.embeddings.create(model="bge-m3", input=["你好"], dimensions=512)
print(len(resp.data[0].embedding), resp.usage.total_tokens)
```
