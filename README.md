<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/logo.svg" alt="VJet Logo" width="320" />
</p>

<p align="center">
  <strong>Light as a library. Fast as vLLM. Built only for vectors.</strong>
</p>

<p align="center">
  <strong>English</strong> · <a href="https://github.com/li-xiu-qi/vjet/blob/main/README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml"><img src="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20ONNX-10B981.svg" alt="Backends: CUDA | ROCm | ONNX" />
</p>

<p align="center">
  <a href="https://li-xiu-qi.github.io/vjet/quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="https://li-xiu-qi.github.io/vjet/">Docs</a> &nbsp;·&nbsp;
  <a href="https://li-xiu-qi.github.io/vjet/benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md">Agent Skill</a>
</p>

General LLM engines like vLLM and SGLang are built for text generation: serving embeddings means 45s+ cold starts and 10+ GB of VRAM. Hugging Face and Sentence-Transformers are easy to import, but slow on variable-length batches.

**VJet** is a lightweight Python inference engine built strictly for embeddings and reranking. Import it like a library, run at engine speed with a fraction of the VRAM, or serve OpenAI / TEI / Cohere-compatible HTTP endpoints with zero heavy runtime.

## Benchmarks at a glance

<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/benchmark-overview.svg" alt="VJet throughput, cold start and VRAM comparison" width="100%" />
</p>

| Metric | VJet | vLLM 0.36 | TEI 1.10 (HTTP) | HF / ST (sorted) |
|---|---|---|---|---|
| `bge-m3` throughput (RTX 3080) | **551.5 texts/s (+8.0%)** | 510.6 texts/s | - | 407.5 texts/s |
| `Qwen3-0.6B` throughput (GB10) | **731.7** (in-proc) / **661.0** (HTTP) | - | 395.1 texts/s | 214.9 texts/s |
| Cold start (RTX 3080) | **7.6 s (~6x faster)** | 45.6 - 49.9 s | - | 7.7 - 9.2 s |
| PyTorch VRAM (`Qwen3-0.6B`, 3080) | **1.5 GB** (5.2 GB total) | 15.1 GB | - | 10.1 GB (15.3 GB total) |
| Parity vs HF (`min_cos_vs_hf`) | **0.99996 - 0.99999** | 0.99995 - 0.99999 | 0.99987 - 0.99999 | Reference |

On CPU, VJet's zero-PyTorch ONNX FP32 backend beats **FastEmbed 0.10 by +8.4%** at cosine `1.0`. Full tables, ROCm numbers, and raw JSON logs: [docs/benchmarks.md](https://li-xiu-qi.github.io/vjet/benchmarks).

## What's inside

| Capability | Entry points | Highlights |
|---|---|---|
| Dense, sparse & ColBERT | `EmbeddingEngine`, `SentenceEncoder` | Packed CUDA `varlen_attn` + fused Triton kernels, one-pass `encode_hybrid`, Sentence-Transformers drop-in wrapper |
| Reranking | `CrossEncoderReranker` | Sequence-classification logits (`bge-reranker-v2-m3`, `0.0` diff vs HF) and CausalLM Yes/No (`Qwen3-Reranker`) |
| Multimodal | `MultiModalEncoder` | `jina-embeddings-v4` text & image single/multi-vectors with inference-time task LoRA switching |
| Zero-PyTorch CPU / edge | `OnnxEmbeddingEngine`, `OnnxReranker` | Runs on `onnxruntime` + Rust `tokenizers` without `torch` or `transformers` |

VJet focuses strictly on vector and rerank inference: no vector database, ANN index, training, or text generation. Full model matrix: [docs/models.md](https://li-xiu-qi.github.io/vjet/models).

## Quickstart

### 1. Install

Requires Python 3.10+. VJet is not on PyPI yet; install from source (install your matching CUDA/ROCm PyTorch wheel first if using GPU):

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# PyTorch text engine (embeddings + reranking)
pip install -e ".[torch]"

# Recommended: fused Triton kernels + HTTP orjson + zero-PyTorch ONNX support
pip install -e ".[torch,kernels,http,onnx]"
```

Base `import vjet` is lazy and requires zero third-party packages. Optional extras: `torch`, `kernels`, `multimodal`, `http`, `onnx`, `export`.

### 2. Python

All engines support `with` context management (`close()` runs on exit). Pass `device="cpu"` on CPU-only machines; Python engines default to `local_files_only=True`, so pass `local_files_only=False` to download from Hugging Face Hub:

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["hello world"], query=True)                         # list[list[float]] (or return_tensors="np"|"pt")
    hybrid = eng.encode_hybrid(["hello"], sparse=True, colbert=True, return_tensors="np")

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank("what is vjet", ["vjet is a vector engine", "pasta recipe"], top_k=1)
    # [{"index": 0, "score": ...}] sorted by score descending
```

### 3. CLI & OpenAI-compatible HTTP server

CLI commands default to `--device cuda` and allow Hub downloads unless `--local-files-only` is passed:

```bash
# Encode or rerank from the command line
vjet encode --model ./bge-m3 --text "hello" --device cpu --local-files-only
vjet rerank --model ./bge-reranker-v2-m3 --query "what is vjet" \
  --doc "vjet is a vector engine" --doc "pasta recipe" --top-k 1 --device cpu --local-files-only

# Start OpenAI / TEI / Cohere-compatible HTTP server (pure stdlib + optional orjson)
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 --port 8000 --api-key "sk-my-secret"
```

Call it with the bundled zero-dependency `EmbeddingClient` (or the official `openai` Python SDK with `base_url="http://127.0.0.1:8000/v1"`):

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["hello"], openai=True)
    top = client.rerank("what is vjet", ["vjet is a vector engine", "pasta recipe"], top_k=1, return_text=True)
```

Full endpoints (`/v1/embeddings`, `/embed`, `/rerank`, `/v1/rerank`, `/health`, `/metrics`) in [docs/http-api.md](https://li-xiu-qi.github.io/vjet/http-api).

### 4. Zero-PyTorch CPU (ONNX)

Export once in an environment with `.[export]`, then run anywhere with only `.[onnx]` (no `torch` or `transformers` needed):

```python
# Step 1 (once, in a .[export] environment)
from vjet import export_onnx_model
export_onnx_model("./bge-m3", "./bge-m3-onnx")
```

```python
# Step 2 (in a .[onnx]-only environment, no PyTorch)
from vjet import OnnxEmbeddingEngine
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["hello"], return_tensors="np")
```

`vjet encode` and `vjet serve` also auto-detect pure ONNX directories (`--backend auto|torch|onnx`).

## Use with your AI coding agent

VJet ships an agent skill at [skills/vjet/SKILL.md](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md) so coding assistants pick the right install extras, entry points, return shapes, and `rerank` parameter names automatically.

Copy it into your project's `.claude/skills/vjet/SKILL.md` (or hand the file path to your assistant). Contributors working inside VJet also have five engineering and optimization skills under `.claude/skills/`, indexed in [AGENTS.md](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md).

## Documentation & community

- **Docs site**: [li-xiu-qi.github.io/vjet](https://li-xiu-qi.github.io/vjet/) ([Quickstart](https://li-xiu-qi.github.io/vjet/quickstart) · [Models](https://li-xiu-qi.github.io/vjet/models) · [HTTP API](https://li-xiu-qi.github.io/vjet/http-api) · [Architecture](https://li-xiu-qi.github.io/vjet/architecture) · [Benchmarks](https://li-xiu-qi.github.io/vjet/benchmarks))
- **Benchmark scripts**: [benchmarks/README.md](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/README.md) · **简体中文**: [README.zh-CN.md](https://github.com/li-xiu-qi/vjet/blob/main/README.zh-CN.md)
- **Contributing**: [CONTRIBUTING.md](https://github.com/li-xiu-qi/vjet/blob/main/CONTRIBUTING.md) · **License**: Apache-2.0 ([LICENSE](https://github.com/li-xiu-qi/vjet/blob/main/LICENSE))
