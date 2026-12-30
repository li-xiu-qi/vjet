---
layout: home
title: VJet
hero:
  name: VJet
  text: Embeddings & reranking inference
  tagline: The high-performance inference engine for embeddings and reranking.
  image:
    src: /logo.svg
    alt: VJet Logo
  actions:
    - theme: brand
      text: Quickstart
      link: /quickstart
    - theme: alt
      text: Benchmarks
      link: /benchmarks
    - theme: alt
      text: GitHub
      link: https://github.com/li-xiu-qi/vjet
features:
  - title: 3.4x faster, 84% less VRAM
    details: Padding-free packed varlen_attn and fused Triton kernels eliminate wasted compute on variable-length text, starting in ~7.6s with 1.5 GB PyTorch VRAM.
  - title: One-pass hybrid retrieval
    details: Compute dense vectors, sparse lexical weights, and ColBERT token multi-vectors in a single forward pass, plus cross-encoder and CausalLM reranking.
  - title: Drop-in OpenAI, TEI & Cohere API
    details: Serve /v1/embeddings, /embed, /rerank, and /v1/rerank directly to OpenAI SDK, Milvus, Qdrant, LangChain, and LlamaIndex with optional orjson acceleration.
  - title: GPU to zero-PyTorch CPU
    details: Run the same API across NVIDIA CUDA, AMD ROCm, and a zero-PyTorch ONNX Runtime + Rust tokenizers backend for edge and CPU deployments.
---

## Built for real-world RAG & search

- **High-throughput vector indexing & online serving**: Replace slow Hugging Face loops or heavyweight 45s-cold-start LLM servers with a dedicated Python engine that pairs directly with Milvus, Qdrant, or any OpenAI SDK client. See [Quickstart](./quickstart.md) and [HTTP API](./http-api.md).
- **Higher recall with one-pass hybrid + rerank**: Combine dense semantics, exact-term sparse weights, and ColBERT late interaction in one `encode_hybrid` call, then rerank top candidates with `bge-reranker-v2-m3` or instruction-steered `Qwen3-Reranker`. See [Task Guides](./guides.md).
- **Lightweight CPU & edge deployment**: Export once to ONNX and deploy anywhere with zero PyTorch or `transformers` dependencies, outperforming FastEmbed FP32 by +8.4% at `1.0` cosine parity. See [Deployment & Tuning](./deployment.md).

## Benchmarks at a glance

![VJet throughput, cold start and VRAM comparison](/benchmark-overview.svg)

Full head-to-head tables vs vLLM, SGLang, TEI, and FastEmbed: [Benchmarks](./benchmarks.md).
