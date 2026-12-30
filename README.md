<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/logo.svg" alt="VJet Logo" width="320" />
</p>

<h3 align="center">
  The high-performance inference engine for embeddings and reranking.
</h3>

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
  <a href="https://li-xiu-qi.github.io/vjet/models">Models</a> &nbsp;·&nbsp;
  <a href="https://li-xiu-qi.github.io/vjet/benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md">Agent Skill</a>
</p>

**VJet** is a dedicated Python inference engine for embeddings, rerankers, and multimodal encoders. Import it directly as a library or run it as an API server, with fast startup, high throughput, and a small memory footprint across GPUs and CPUs.

**Fast by design**
- **Padding-free packed execution**: CUDA `varlen_attn` + fused Triton kernels (RMSNorm, rotary, SwiGLU) eliminate padding waste on variable-length batches.
- **One-pass multi-vector heads**: compute dense vectors, sparse lexical weights, and ColBERT token multi-vectors in a single backbone forward pass via `encode_hybrid`.
- **Zero-PyTorch CPU / edge runtime**: `OnnxEmbeddingEngine` and `OnnxReranker` run on `onnxruntime` + Rust `tokenizers` with no `torch` or `transformers` installed.
- **Low-overhead HTTP serving**: pure-stdlib HTTP/1.1 keep-alive server with optional `orjson` direct NumPy serialization.

**Drop-in compatibility**
- **OpenAI, TEI & Cohere/Jina APIs**: `/v1/embeddings`, `/embed`, `/rerank`, `/v1/rerank`, `/health`, `/metrics` out of the box.
- **RAG & vector DB ready**: pairs cleanly as the embedding and reranking compute layer for Milvus, Qdrant, LangChain, and LlamaIndex via standard OpenAI/TEI/Cohere clients.
- **Sentence-Transformers wrapper**: drop-in `SentenceEncoder` (`encode`, `similarity`).
- **Extensible without forking**: register custom Hugging Face architectures via `register_profile_builder` and `register_packed_adapter`.

## Benchmarks & comparison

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

On CPU, VJet ONNX FP32 beats **FastEmbed 0.10 by +8.4%** at cosine `1.0`. Full tables, ROCm data, and raw JSON logs: [Benchmarks](https://li-xiu-qi.github.io/vjet/benchmarks).

| Dimension | **VJet** | vLLM / SGLang | HF TEI | FastEmbed | Sentence-Transformers |
|---|---|---|---|---|---|
| Python library + CLI + HTTP | **✅ All three** | ⚠️ Heavy runtime | ❌ HTTP only | ❌ Lib only | ❌ Lib only |
| Dense embeddings | **✅** | ✅ | ✅ | ✅ | ✅ |
| One-pass Dense + Sparse + ColBERT | **✅** | ❌ | ❌ (SPLADE only) | ❌ (separate) | ❌ |
| Reranking (Classifier + CausalLM) | **✅ Both** | ✅ | ⚠️ Classifier | ⚠️ ONNX only | ✅ |
| Multimodal embeddings | **✅ (`jina-v4`)** | ⚠️ Select VLMs | ❌ | ✅ (CLIP) | ✅ (CLIP) |
| CUDA packed `varlen_attn` + Triton | **✅** | ✅ | ✅ (FlashAttn) | ❌ | ❌ (padded) |
| Zero-PyTorch CPU (ONNX) | **✅** | ❌ | ✅ (Rust) | ✅ | ⚠️ Optional |
| Cold start & VRAM (`Qwen3-0.6B`, 3080) | **7.6 s / 1.5 GB torch** | 45 - 50 s / 13 - 15 GB | Fast (Rust) | Fast (ONNX) | ~9 s / 3 - 10 GB |

## Supported models & hardware

| Task | Architecture | Models |
|---|---|---|
| Dense + Sparse + ColBERT | XLM-RoBERTa | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) |
| Dense (causal) | Qwen3 / Qwen2 | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [BAAI/bge-code-v1](https://huggingface.co/BAAI/bge-code-v1), [jinaai/jina-code-embeddings-0.5b](https://huggingface.co/jinaai/jina-code-embeddings-0.5b) |
| Dense (encoder) | BERT / MPNet / ModernBERT / Nomic / GTE / Gemma | [BAAI/bge-base-zh-v1.5](https://huggingface.co/BAAI/bge-base-zh-v1.5), [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5), [Alibaba-NLP/gte-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-modernbert-base), [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5), [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m), [jinaai/jina-embeddings-v3](https://huggingface.co/jinaai/jina-embeddings-v3), [jinaai/jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) |
| Reranking | Cross-encoder / CausalLM | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), ModernBERT rerankers, [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| Multimodal (text + image) | Jina v4 | [jinaai/jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4) |

| Platform | Backend | Acceleration |
|---|---|---|
| **NVIDIA CUDA** (x86_64 & ARM64 / GB10) | PyTorch (`[torch,kernels]`) | Packed `varlen_attn` + fused Triton kernels (`qwen3`, `qwen2`, CLS `xlm-roberta`); length-sorted padded on other families |
| **AMD ROCm** (RDNA 3.5 / 8060S) | PyTorch (`[torch]`) | Length-sorted padded + AOTriton (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`) |
| **CPU / Edge / DirectML** (x86_64 & ARM64) | ONNX Runtime (`[onnx]`) | Zero-PyTorch `onnxruntime` + Rust `tokenizers` (FP32 / INT8) |
| **CPU** (any OS) | PyTorch (`[torch]`, `device="cpu"`) | Length-sorted padded |

Full matrix and custom model registration: [Model Coverage](https://li-xiu-qi.github.io/vjet/models) · [Deployment & Tuning](https://li-xiu-qi.github.io/vjet/deployment).

## Quickstart

### Install

Requires Python 3.10+. Install from source (install your matching CUDA/ROCm PyTorch wheel first if using GPU):

```bash
git clone https://github.com/li-xiu-qi/vjet.git && cd vjet
pip install -e ".[torch,kernels,http,onnx]"   # or ".[torch]" / ".[onnx]"
```

### Python

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["hello world"], query=True)
    hybrid = eng.encode_hybrid(["hello"], sparse=True, colbert=True, return_tensors="np")

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank("what is vjet", ["vjet is a vector engine", "pasta recipe"], top_k=1)
```

### CLI & HTTP server

```bash
vjet encode --model ./bge-m3 --text "hello" --device cpu --local-files-only
vjet bench --model ./bge-m3 --compare-padded --local-files-only
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 --port 8000 --api-key "sk-my-secret"
```

Call with the official OpenAI Python SDK (`base_url="http://127.0.0.1:8000/v1"`) or VJet's zero-dependency `EmbeddingClient`:

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["hello"], openai=True)
    top = client.rerank("what is vjet", ["vjet is a vector engine", "pasta recipe"], top_k=1, return_text=True)
```

See [Quickstart](https://li-xiu-qi.github.io/vjet/quickstart) for pure CPU ONNX export/inference and [Task Guides](https://li-xiu-qi.github.io/vjet/guides) for hybrid scoring, Qwen3-Reranker, and multimodal encoding.

## Agent Skills

VJet includes a ready-to-use skill for AI coding assistants at [skills/vjet/SKILL.md](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md). Copy it to `.claude/skills/vjet/SKILL.md` in your project so assistants use the right extras, entry points, and API schemas automatically. Contributors working inside VJet have five engineering skills under `.claude/skills/` (indexed in [AGENTS.md](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md)).

## Documentation & community

- **Docs**: [li-xiu-qi.github.io/vjet](https://li-xiu-qi.github.io/vjet/) ([Quickstart](https://li-xiu-qi.github.io/vjet/quickstart) · [Tutorials](https://li-xiu-qi.github.io/vjet/tutorials) · [Guides](https://li-xiu-qi.github.io/vjet/guides) · [Models](https://li-xiu-qi.github.io/vjet/models) · [HTTP API](https://li-xiu-qi.github.io/vjet/http-api) · [Deployment](https://li-xiu-qi.github.io/vjet/deployment) · [Reference](https://li-xiu-qi.github.io/vjet/reference) · [Architecture](https://li-xiu-qi.github.io/vjet/architecture) · [Benchmarks](https://li-xiu-qi.github.io/vjet/benchmarks))
- **Benchmark scripts**: [benchmarks/README.md](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/README.md) · **简体中文**: [README.zh-CN.md](https://github.com/li-xiu-qi/vjet/blob/main/README.zh-CN.md)
- **Contributing**: [CONTRIBUTING.md](https://github.com/li-xiu-qi/vjet/blob/main/CONTRIBUTING.md) · **License**: Apache-2.0 ([LICENSE](https://github.com/li-xiu-qi/vjet/blob/main/LICENSE))
