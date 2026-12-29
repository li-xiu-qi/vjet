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
  - title: Fast, focused execution
    details: Padding-free packed varlen_attn + fused Triton kernels on CUDA, length-sorted padded fallback on ROCm/CPU, and a zero-PyTorch ONNX Runtime backend.
  - title: One-pass multi-vector heads
    details: Dense vectors, sparse lexical weights, and ColBERT token multi-vectors from a single backbone pass via encode_hybrid, plus cross-encoder and causal Yes/No rerankers.
  - title: Standards-compatible HTTP
    details: OpenAI /v1/embeddings, TEI /embed, and Cohere/Jina rerank protocols with optional orjson serialization and Bearer auth, without FastAPI or Go.
  - title: Verified parity, honest numbers
    details: Every benchmark records worst-case cosine parity (min_cos_vs_hf) against Hugging Face on identical corpus, precision, and max_length.
---

## Why VJet exists

General LLM serving engines (vLLM, SGLang) are built first for autoregressive text generation: serving embeddings means 45s+ cold starts and 10+ GB of VRAM. Hugging Face and Sentence-Transformers are easy to import, but slow on variable-length batches.

**VJet** gives you both: a lightweight Python package that starts in seconds, uses a fraction of the GPU memory, and exposes clean Python, CLI, and HTTP interfaces.

## Benchmarks at a glance

![VJet throughput, cold start and VRAM comparison](/benchmark-overview.svg)

Full tables, ROCm numbers, and raw JSON logs live in [Benchmarks](./benchmarks.md).

## Scope boundary

- **In scope**: dense embeddings, sparse lexical weights, ColBERT multi-vectors, cross-encoder and causal Yes/No reranking, multimodal embeddings (`jina-embeddings-v4`).
- **Out of scope**: model training, vector databases or ANN/PLAID indexes, retrieval orchestration, and LLM text generation.
