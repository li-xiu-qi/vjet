<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/logo.svg" alt="VJet Logo" width="320" />
</p>

<p align="center">
  <strong>Light as a library. Fast as vLLM. Built only for vectors.</strong>
</p>

<p align="center">
  <a href="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml"><img src="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20ONNX-10B981.svg" alt="Backends: CUDA | ROCm | ONNX" />
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/README.zh-CN.md"><img src="https://img.shields.io/badge/文档-简体中文-0EA5E9.svg" alt="简体中文" /></a>
</p>

**VJet** is a lightweight, multi-paradigm vector inference engine written in Python: dense embeddings, sparse lexical weights, ColBERT multi-vectors, cross-encoder and causal Yes/No reranking, and multimodal embeddings — in one Python library, CLI, and OpenAI / TEI / Cohere-compatible HTTP server.

- **Fast without heavy serving runtime**: on RTX Spark (GB10) beats TEI by **+36% to +67%** over HTTP; on x86 RTX 3080 beats **vLLM 0.36.0 by +8.0%** on BGE-M3 and matches vLLM on Qwen3-0.6B with **~6x faster cold start** and **1.3–1.5 GB** PyTorch VRAM; on CPU ONNX FP32 beats **FastEmbed 0.10.0 by +8.4%**.
- **Cross-hardware**: NVIDIA CUDA (packed `varlen_attn` + fused Triton kernels), AMD ROCm (automatic padded fallback + AOTriton), and zero-PyTorch **ONNX Runtime** on CPU / DirectML / GPU.
- **Honest numbers**: every benchmark records worst-case cosine parity (`min_cos_vs_hf`) against Hugging Face on the same corpus, precision and `max_length`.

I focus strictly on **computing vectors and relevance scores fast** — no vector database, ANN/PLAID index, retrieval pipeline, training, or text generation.

## Supported capabilities

1. **Dense + sparse + ColBERT embeddings**: `EmbeddingEngine` (`BGE`, `Qwen3-Embedding`, `jina-embeddings-v5`, `modernbert`, `nomic`/`gte`, `gemma`/`embeddinggemma`, etc.) with one-pass `encode_hybrid` and `return_tensors="np"|"pt"`. For Sentence-Transformers callers, `SentenceEncoder` offers a drop-in `encode(..., convert_to_numpy=...)` / `similarity(...)` wrapper. All primary classes below are importable directly from `vjet`. Full matrix: [docs/models.md](https://github.com/li-xiu-qi/vjet/blob/main/docs/models.md).
2. **Reranking**: `CrossEncoderReranker` for sequence-classification logits (`bge-reranker-v2-m3`, exact logit parity) and CausalLM Yes/No models (`Qwen3-Reranker` official chat template, left padding/truncation, `P(yes)` probability).
3. **Multimodal**: `MultiModalEncoder` on `jina-embeddings-v4` for text and image single-vectors (2048-d) or native 128-d multi-vectors with task LoRA switching.

## Install

Python >= 3.10. Install the `torch` wheel matching your CUDA/ROCm platform first if using GPU, then:

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# Text embedding + reranking
pip install -e ".[torch]"

# Recommended extras: Triton kernels, HTTP orjson, ONNX CPU/DirectML
pip install -e ".[torch,kernels,http,onnx]"
```

- `pip install vjet` is not yet published on PyPI; install from source (above).
- Base `import vjet` uses lazy imports and requires **zero third-party packages** (profiles, stdlib HTTP server, sparse/batching helpers).
- ONNX inference needs only `.[onnx]` (`onnxruntime`, Rust `tokenizers`, `numpy`) — **no `torch` or `transformers`** when `tokenizer.json` is present. Exporting ONNX needs `.[export]`.
- `EmbeddingEngine` and `CrossEncoderReranker` default to `local_files_only=True`. Pass `local_files_only=False` (or a local directory) explicitly; CLI defaults `local_files_only=False` unless `--local-files-only` is passed.

## Quick start

All engines and rerankers support `with` context management (`close()` runs automatically on exit). Use `device="cpu"` for PyTorch CPU inference, or ONNX below for zero-PyTorch CPU runs.

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["hello world"], query=True)   # list[list[float]] by default; pass return_tensors="np"|"pt" for arrays/tensors
    sparse = eng.encode_sparse(["hello world"], query=True)  # list[dict[int, float]] ({token_id: weight})
    both = eng.encode_hybrid(["hello"], sparse=True, colbert=True, return_tensors="np")  # {"dense": ..., "sparse": [...], "colbert": [...]}

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    # list[{"index": int, "score": float}] sorted by score desc; "score" is raw logit for classifier rerankers
    ranked = rr.rank("what is vjet", ["vjet is a vector engine", "pasta recipe"], top_k=1)
```

Pure CPU without PyTorch (`pip install -e ".[onnx]"`). `OnnxEmbeddingEngine` takes a **local directory** containing `model.onnx` and `tokenizer.json` (not a Hub repo id). Export the model once from an environment with `[export]` (needs PyTorch):

```python
# Run once in a .[export] environment (requires torch)
from vjet import export_onnx_model

export_onnx_model("./bge-m3", "./bge-m3-onnx")
```

Then run inference in the `.[onnx]`-only environment (no PyTorch needed):

```python
from vjet import OnnxEmbeddingEngine

with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["hello"], return_tensors="np")
```

The same ONNX directory also works from the CLI (no `--backend` needed; `auto` detects pure ONNX directories). Start `serve` in its own terminal:

```bash
vjet encode --model ./bge-m3-onnx --text "hello" --device cpu --local-files-only
vjet serve --model ./bge-m3-onnx --port 8000 --device cpu
```
CLI notes: `vjet encode` and `vjet serve` default to `--device cuda` (pass `--device cpu` on CPU-only machines). All three subcommands accept `--backend auto|torch|onnx`.

## CLI & HTTP server

```bash
vjet encode --model /path/to/bge-m3 --text "hello" --device cpu --local-files-only

vjet rerank --model /path/to/bge-reranker-v2-m3 --query "what is vjet" \
  --doc "vjet is a vector engine" --doc "pasta recipe" --top-k 1 --device cpu --local-files-only

vjet serve --model /path/to/bge-m3 --host 0.0.0.0 --port 8000 \
  --rerank-model /path/to/bge-reranker-v2-m3 --api-key "sk-my-secret"
```

Verify a running server (or use `from openai import OpenAI` with `base_url="http://127.0.0.1:8000/v1"`):

```bash
curl -s http://127.0.0.1:8000/v1/embeddings -H "Authorization: Bearer sk-my-secret" \
  -H "Content-Type: application/json" -d '{"input": "hello", "model": "default"}'
```

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["hello"], openai=True)  # list[list[float]] via OpenAI /v1/embeddings
    top = client.rerank("what is vjet", ["vjet is a vector engine", "pasta recipe"], top_k=1, return_text=True)
```

`client.rerank` requires the server to be started with `--rerank-model` (otherwise it raises `RuntimeError` with `reranking not available`).

`vjet serve` exposes OpenAI `POST /v1/embeddings`, TEI `POST /embed` and `POST /rerank`, Cohere/Jina `POST /v1/rerank`, plus `GET /health`, `/info`, `/metrics`, `/v1/models` over HTTP/1.1 keep-alive — pure stdlib + optional `orjson`. Full reference: [docs/http-api.md](https://github.com/li-xiu-qi/vjet/blob/main/docs/http-api.md).

## AI coding assistants

VJet ships a dedicated skill for coding assistants: [skills/vjet/SKILL.md](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md). It teaches assistants the right install extras, entrypoint arguments, return shapes and `rerank` parameter names (`documents` / `top_k` in Python vs `texts` / `top_n` in HTTP).

Copy it into your own project's `.claude/skills/vjet/SKILL.md` (or pass the file path directly to your assistant). You do not need to vendor the whole VJet repo to use it. Contributors developing VJet itself have five engineering and performance skills under `.claude/skills/`, indexed in [AGENTS.md](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md).

## Documentation & benchmarks

- **Documentation site (VitePress)**: [li-xiu-qi.github.io/vjet](https://li-xiu-qi.github.io/vjet/) · [Architecture](https://github.com/li-xiu-qi/vjet/blob/main/docs/architecture.md) · [Model coverage](https://github.com/li-xiu-qi/vjet/blob/main/docs/models.md)
- **Measured benchmarks**: [docs/benchmarks.md](https://github.com/li-xiu-qi/vjet/blob/main/docs/benchmarks.md) · [Benchmark scripts](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/README.md)
- **简体中文 README**: [README.zh-CN.md](https://github.com/li-xiu-qi/vjet/blob/main/README.zh-CN.md)
- **Contributing**: [CONTRIBUTING.md](https://github.com/li-xiu-qi/vjet/blob/main/CONTRIBUTING.md) · **License**: Apache-2.0 ([LICENSE](https://github.com/li-xiu-qi/vjet/blob/main/LICENSE))
