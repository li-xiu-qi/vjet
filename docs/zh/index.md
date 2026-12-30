---
layout: home
title: VJet
hero:
  name: VJet
  text: 向量与重排推理引擎
  tagline: 专为向量嵌入与重排序打造的高性能推理引擎。
  image:
    src: /logo.svg
    alt: VJet Logo
  actions:
    - theme: brand
      text: 快速上手
      link: /zh/quickstart
    - theme: alt
      text: 基准实测
      link: /zh/benchmarks
    - theme: alt
      text: GitHub
      link: https://github.com/li-xiu-qi/vjet
features:
  - title: 提速 3.4 倍，显存降 84%
    details: CUDA 无填充打包 varlen_attn 与融合 Triton 算子消除变长文本的填充浪费，约 7.6 秒冷启动、仅占 1.5 GB PyTorch 显存。
  - title: 一次前向搞定三路混合检索
    details: encode_hybrid 单次前向同时输出稠密向量、稀疏词权重和 ColBERT 多向量，内置交叉编码器与 CausalLM 指令重排。
  - title: 无缝接入现有 RAG 生态
    details: 原生兼容 OpenAI /v1/embeddings、TEI /embed 和 Cohere /v1/rerank，可直接作为 Milvus、Qdrant、LangChain、LlamaIndex 的算力层。
  - title: 从 CUDA GPU 到零 PyTorch CPU
    details: 一套接口覆盖 NVIDIA CUDA、AMD ROCm 以及不依赖 PyTorch 的 ONNX Runtime + Rust 分词后端，轻松落地云端与端侧。
---

## 为真实检索与 RAG 场景设计

- **高吞吐入库与低延迟在线服务**：替代慢吞吞的原生 Hugging Face 推理循环，也不必为了算向量去背 45 秒冷启动、十几 GB 显存的重型大模型引擎。直接对接 OpenAI SDK、Milvus 或 Qdrant，详见 [快速上手](./quickstart.md) 与 [HTTP API](./http-api.md)。
- **三路混合召回 + 精排拉满检索效果**：一次 `encode_hybrid` 同时拿到语义向量、关键词稀疏权重和 ColBERT 多向量，再用 `bge-reranker-v2-m3` 或支持自定义指令的 `Qwen3-Reranker` 做精排。详见 [进阶用法](./guides.md)。
- **极简 CPU 与端侧部署**：导出一次 ONNX 即可彻底脱离 PyTorch 和 `transformers` 运行，FP32 精度下比 FastEmbed 快 +8.4%。详见 [部署、调优与排障](./deployment.md)。

## 性能概览

![VJet 吞吐量、冷启动与显存占用对比图](/benchmark-overview-zh.svg)

与 vLLM、SGLang、TEI、FastEmbed 的完整实测数据见 [基准实测](./benchmarks.md)。
