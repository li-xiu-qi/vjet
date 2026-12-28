---
layout: home
title: VJet
hero:
  name: VJet
  text: 轻量级向量推理引擎
  tagline: 像普通 Python 库一样轻，跑出推理引擎的速度。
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
  - title: 跨硬件高效推理
    details: CUDA 上用无填充打包 varlen_attn 和融合 Triton 算子加速，ROCm 与 CPU 自动切换为按长度排序的 padded 路径，同时提供不依赖 PyTorch 的 ONNX Runtime 后端。
  - title: 单次前向输出多种向量
    details: 调用 encode_hybrid 只需一次前向计算，即可同时得到稠密向量、稀疏词权重和 ColBERT 多向量，并内置交叉编码器与因果 Yes/No 重排器。
  - title: 兼容主流 HTTP 协议
    details: 内置基于标准库的 HTTP 服务，兼容 OpenAI /v1/embeddings、TEI /embed 和 Cohere/Jina rerank 协议，可选 orjson 加速和 Bearer 鉴权。
  - title: 精度对齐、数据透明
    details: 每项基准测试都在相同语料、精度和 max_length 下统计与 Hugging Face 的最差余弦相似度（min_cos_vs_hf），并提供原始结果日志。
---

## 为什么做 VJet

vLLM、SGLang 这类通用大模型服务引擎主要面向文本生成，用它们跑向量接口往往要等几十秒冷启动、占用大量显存；Hugging Face 和 Sentence-Transformers 导入方便，但在变长文本批量推理上吞吐偏低。

**VJet** 把两者的优点合二为一：作为一个轻量 Python 包，几秒钟就能启动，只占一小部分显存，同时提供 Python API、命令行工具和兼容主流协议的 HTTP 服务。

## 性能概览

![VJet 吞吐量、冷启动与显存占用对比图](/benchmark-overview-zh.svg)

完整测试数据、ROCm 对比与原始 JSON 结果见 [基准实测](./benchmarks.md)。

## 能力边界

- **支持范围**：稠密向量、稀疏词权重、ColBERT 多向量、交叉编码器与因果 Yes/No 重排、图文多模态向量（`jina-embeddings-v4`）。
- **明确不做**：模型训练、向量数据库或 ANN/PLAID 索引、检索编排以及大模型文本生成。
