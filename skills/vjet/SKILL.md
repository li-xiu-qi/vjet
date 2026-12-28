---
name: vjet
description: Use the VJet vector inference library correctly in Python, CLI or HTTP code. Use when a project uses VJet, EmbeddingEngine, OnnxEmbeddingEngine, CrossEncoderReranker, EmbeddingClient or vjet CLI for dense, sparse, ColBERT or reranking inference and you need the right install extra, arguments, defaults and output shapes.
---

# VJet Usage Guide

VJet is a multi-paradigm vector inference engine (dense embeddings, sparse lexical weights, ColBERT token vectors, cross-encoder reranking, multimodal embeddings) with PyTorch and pure ONNX runtimes plus an OpenAI-compatible HTTP server.

## Install the right extra (not yet on PyPI)

Install from the source repository checkout. Do not write plain `pip install vjet` because the package has not been published to PyPI:

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet
# PyTorch inference (dense + sparse + ColBERT + reranking)
pip install -e ".[torch]"
# Pure CPU ONNX inference without PyTorch
pip install -e ".[onnx]"
# ONNX export / quantization (requires torch, run in its own environment)
pip install -e ".[export]"
# HTTP server extras (orjson); combine with torch or onnx as needed
pip install -e ".[http]"
```

`EmbeddingClient` (`vjet.client`) is pure standard library and can call a remote VJet server from any Python >= 3.10 environment without installing torch.

## Entrypoint routing

| Scenario | Entrypoint | Reference |
| --- | --- | --- |
| Local GPU/PyTorch dense, sparse, ColBERT, hybrid | `vjet.EmbeddingEngine` | https://github.com/li-xiu-qi/vjet/blob/main/docs/quickstart.md |
| Local cross-encoder reranking | `vjet.CrossEncoderReranker` (`rank(query, documents, top_k=...)`) | https://github.com/li-xiu-qi/vjet/blob/main/docs/models.md |
| Pure CPU inference without torch | `vjet.OnnxEmbeddingEngine`, `vjet.OnnxReranker` | https://github.com/li-xiu-qi/vjet/blob/main/docs/quickstart.md |
| Call a running VJet HTTP server | `vjet.EmbeddingClient` (stdlib) or OpenAI SDK (`base_url="http://host:port/v1"`) | https://github.com/li-xiu-qi/vjet/blob/main/docs/http-api.md |
| CLI | `vjet encode`, `vjet rerank`, `vjet serve` | Run `vjet <cmd> --help` for exact flags |

## Verified minimal examples

PyTorch dense encode (note: `EmbeddingEngine` defaults to `device="cuda"` and `local_files_only=True`):

```python
from vjet import EmbeddingEngine

with EmbeddingEngine("/path/to/bge-m3", device="cpu", local_files_only=True) as eng:
    vecs = eng.encode(["hello world"])
    sparse = eng.encode_sparse(["hello world"])  # needs sparse head; raises ValueError if absent
```

ONNX export (run once in `.[export]` environment):

```python
from vjet import export_onnx_model
export_onnx_model("./bge-m3", "./bge-m3-onnx", quantize_int8=False)
```

Pure ONNX inference (run in a separate `.[onnx]` environment with no torch):

```python
from vjet import OnnxEmbeddingEngine
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["hello"], return_tensors="np")
```

HTTP server and stdlib client (`client.rerank` requires `--rerank-model` on the server):

```bash
vjet serve --model /path/to/bge-m3 --rerank-model /path/to/bge-reranker-v2-m3 --api-key "sk-my-secret" --device cpu
```

```python
from vjet import EmbeddingClient
with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["hello"])
    ranked = client.rerank("what is vjet", documents=["d0", "d1"], top_k=1, return_text=True)
```

CLI notes: `vjet encode` supports `--device`, `--backend auto|torch|onnx`, `--local-files-only` and prints JSON with `"backend"` and `"data"`. `vjet rerank` supports `--query`, `--doc`, `--top-k`. `vjet serve` supports `--backend auto|torch|onnx`. Two CLI vs Python differences to watch: CLI commands default to `--device cuda` (pass `--device cpu` on CPU machines) and Hub download is allowed unless you pass `--local-files-only` (whereas Python `EmbeddingEngine` defaults to `local_files_only=True`).

## How to read the outputs

- `encode` returns dense vectors as Python `list[list[float]]` (or numpy/torch arrays when `return_tensors` is passed, e.g. `return_tensors="np"`). For BGE-M3 each vector has 1024 floats.
- `encode_hybrid(texts, sparse=True, colbert=True)` returns a `HybridOutput` dict with keys `"dense"`, `"sparse"`, `"colbert"`. Sparse and ColBERT keys are only populated if their heads were loaded (`sparse` / `colbert` must be explicitly set `True` in `encode_hybrid`; both default to `False`).
- Sparse output (`encode_sparse`) is `list[dict[int, float]]` mapping token id to lexical weight per text, not a dense vector.
- ColBERT (`encode_colbert`) returns a list of per-text 2D token vectors because token lengths differ; do not treat it as one fixed matrix.
- Rerank `rank` / `client.rerank` returns `{"index": ..., "score": ...}` dicts (plus `"text"` when `return_text=True`). `index` is the position in the **original input documents list**, sorted by descending score (ties broken by smaller `index`).
- Rerank `score` meaning: standard scalar-head models (like `bge-reranker-v2-m3`) output **raw logits** (can be negative or > 1, e.g. `5.31`, NOT a `[0, 1]` probability). Only `rerank_head == "causal_yes_no"` models return softmax yes-probabilities in `[0, 1]`.

## High-frequency pitfalls (avoid these)

1. `EmbeddingEngine("BAAI/bge-m3")` fails offline by default because `local_files_only=True`. Pass `local_files_only=False` for first-time Hub download or point `model` at a local directory.
2. `OnnxEmbeddingEngine("BAAI/bge-m3")` raises an error: ONNX classes only take a local directory containing `model.onnx` (or `model_int8.onnx`) and `tokenizer.json`. Export first with `export_onnx_model`.
3. If `model_int8.onnx` exists in an ONNX folder it is preferred automatically; pass `onnx_path="/path/to/folder/model.onnx"` to force FP32.
4. `export_onnx_model` needs torch (`[export]` extra); never call it from a pure `.[onnx]` environment or example.
5. Calling `EmbeddingClient.rerank` against a server started without `--rerank-model` raises `RuntimeError` containing `reranking not available`.
6. In Python `EmbeddingClient.rerank(query, documents, top_k=...)` uses keyword names `documents` and `top_k`, whereas the raw HTTP `/rerank` JSON body uses `"texts"` and `"top_n"`. Do not mix them up.
7. `vjet serve` runs in the foreground. Start it in its own process, poll `GET /health` until it returns 200, then run clients. Default port is 8000 unless `--port` overrides it.
