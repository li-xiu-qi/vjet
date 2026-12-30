<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/logo.svg" alt="VJet Logo" width="320" />
</p>

<h3 align="center">
  专为向量嵌入与重排序打造的高性能推理引擎。
</h3>

<p align="center">
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml"><img src="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20ONNX-10B981.svg" alt="Backends: CUDA | ROCm | ONNX" />
</p>

<p align="center">
  <a href="https://li-xiu-qi.github.io/vjet/zh/quickstart">快速上手</a> &nbsp;·&nbsp;
  <a href="https://li-xiu-qi.github.io/vjet/zh/">在线文档</a> &nbsp;·&nbsp;
  <a href="https://li-xiu-qi.github.io/vjet/zh/models">模型矩阵</a> &nbsp;·&nbsp;
  <a href="https://li-xiu-qi.github.io/vjet/zh/benchmarks">基准实测</a> &nbsp;·&nbsp;
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md">Agent Skill</a>
</p>

**VJet** 是一个面向向量嵌入、文档重排与多模态编码的 Python 推理引擎。既能像普通 Python 库一样直接调用，也能独立部署为 API 服务，在 GPU 和 CPU 上兼顾快启动、高吞吐与低显存占用。

**性能设计**
- **无填充打包执行**：CUDA 上结合 `varlen_attn` 与融合 Triton 算子（RMSNorm、rotary、SwiGLU），消除变长批量的填充浪费。
- **单次前向多路输出**：`encode_hybrid` 一次骨干前向同时算出稠密向量、稀疏词权重和 ColBERT 多向量。
- **零 PyTorch 的 CPU / 端侧后端**：`OnnxEmbeddingEngine` 与 `OnnxReranker` 基于 `onnxruntime` 和 Rust `tokenizers`，无需安装 `torch` 或 `transformers`。
- **低开销 HTTP 服务**：纯标准库 HTTP/1.1 keep-alive 服务，可选 `orjson` 直接序列化 NumPy 数组。

**生态无缝兼容**
- **兼容主流协议**：开箱提供 OpenAI `/v1/embeddings`、TEI `/embed` 与 `/rerank`、Cohere/Jina `/v1/rerank`、`/health` 与 `/metrics`。
- **无缝搭配 RAG 与向量库**：可直接作为 Milvus、Qdrant、LangChain、LlamaIndex 的轻量向量与重排算力层。
- **Sentence-Transformers 兼容层**：内置 `SentenceEncoder`（`encode`、`similarity`），低成本迁移现有代码。
- **免改源码扩展**：通过 `register_profile_builder` 和 `register_packed_adapter` 接入自定义 Hugging Face 模型架构。

## 性能与对比

<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/benchmark-overview-zh.svg" alt="VJet 吞吐量、冷启动与显存占用对比图" width="100%" />
</p>

| 指标 | VJet | vLLM 0.36 | TEI 1.10 (HTTP) | HF / ST (排序) |
|---|---|---|---|---|
| `bge-m3` 吞吐（RTX 3080） | **551.5 texts/s (+8.0%)** | 510.6 texts/s | - | 407.5 texts/s |
| `Qwen3-0.6B` 吞吐（GB10） | **731.7** (进程内) / **661.0** (HTTP) | - | 395.1 texts/s | 214.9 texts/s |
| 冷启动时间（RTX 3080） | **7.6 s（快约 6 倍）** | 45.6 - 49.9 s | - | 7.7 - 9.2 s |
| PyTorch 显存（`Qwen3-0.6B`, 3080） | **1.5 GB**（总占用 5.2 GB） | 15.1 GB | - | 10.1 GB（总占用 15.3 GB） |
| 相对 HF 精度（`min_cos_vs_hf`） | **0.99996 - 0.99999** | 0.99995 - 0.99999 | 0.99987 - 0.99999 | 参考基准 |

在 CPU 上，VJet ONNX FP32 在余弦 `1.0` 下比 **FastEmbed 0.10 快 +8.4%**。完整数据、ROCm 对比与原始 JSON 日志见 [基准实测](https://li-xiu-qi.github.io/vjet/zh/benchmarks)。

| 对比维度 | **VJet** | vLLM / SGLang | HF TEI | FastEmbed | Sentence-Transformers |
|---|---|---|---|---|---|
| Python 库 + CLI + HTTP | **✅ 三合一** | ⚠️ 重型运行时 | ❌ 仅 HTTP | ❌ 仅库 | ❌ 仅库 |
| 稠密向量（Dense） | **✅** | ✅ | ✅ | ✅ | ✅ |
| 单次前向 Dense + Sparse + ColBERT | **✅** | ❌ | ❌（仅 SPLADE） | ❌（分开跑） | ❌ |
| 文档重排（分类头 + CausalLM） | **✅ 双支持** | ✅ | ⚠️ 仅分类头 | ⚠️ 仅 ONNX | ✅ |
| 多模态向量 | **✅（`jina-v4`）** | ⚠️ 部分 VLM | ❌ | ✅（CLIP） | ✅（CLIP） |
| CUDA 打包 `varlen_attn` + Triton | **✅** | ✅ | ✅（FlashAttn） | ❌ | ❌（padded） |
| 无 PyTorch 纯 CPU（ONNX） | **✅** | ❌ | ✅（Rust） | ✅ | ⚠️ 可选 |
| 启动与显存（`Qwen3-0.6B`, 3080） | **7.6 s / 1.5 GB torch** | 45 - 50 s / 13 - 15 GB | 快（Rust） | 快（ONNX） | 约 9 s / 3 - 10 GB |

## 支持的模型与硬件

| 推理类型 | 架构 | 支持的模型 |
|---|---|---|
| Dense + Sparse + ColBERT | XLM-RoBERTa | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) |
| Dense（因果） | Qwen3 / Qwen2 | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)、[BAAI/bge-code-v1](https://huggingface.co/BAAI/bge-code-v1)、[jinaai/jina-code-embeddings-0.5b](https://huggingface.co/jinaai/jina-code-embeddings-0.5b) |
| Dense（编码器） | BERT / MPNet / ModernBERT / Nomic / GTE / Gemma | [BAAI/bge-base-zh-v1.5](https://huggingface.co/BAAI/bge-base-zh-v1.5)、[BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)、[Alibaba-NLP/gte-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-modernbert-base)、[nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)、[google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)、[jinaai/jina-embeddings-v3](https://huggingface.co/jinaai/jina-embeddings-v3)、[jinaai/jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) |
| 重排（Rerank） | Cross-encoder / CausalLM | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)、ModernBERT rerankers、[Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| 图文多模态 | Jina v4 | [jinaai/jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4) |

| 硬件平台 | 后端 | 加速方式 |
|---|---|---|
| **NVIDIA CUDA**（x86_64 与 ARM64 / GB10） | PyTorch（`[torch,kernels]`） | 打包 `varlen_attn` + 融合 Triton 算子（`qwen3`、`qwen2`、CLS `xlm-roberta`）；其余模型走按长度排序 padded |
| **AMD ROCm**（RDNA 3.5 / 8060S） | PyTorch（`[torch]`） | 按长度排序 padded + AOTriton（`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`） |
| **CPU / 端侧 / DirectML**（x86_64 与 ARM64） | ONNX Runtime（`[onnx]`） | 零 PyTorch 的 `onnxruntime` + Rust `tokenizers`（FP32 / INT8） |
| **CPU**（全平台） | PyTorch（`[torch]`，`device="cpu"`） | 按长度排序 padded |

完整支持矩阵与自定义架构接入见 [模型支持矩阵](https://li-xiu-qi.github.io/vjet/zh/models) · [部署、调优与排障](https://li-xiu-qi.github.io/vjet/zh/deployment)。

## 快速上手

### 安装

需要 Python 3.10+，当前从源码安装（使用 GPU 请先装好对应 CUDA 或 ROCm 版本的 PyTorch）：

```bash
git clone https://github.com/li-xiu-qi/vjet.git && cd vjet
pip install -e ".[torch,kernels,http,onnx]"   # 或按需装 ".[torch]" / ".[onnx]"
```

### Python

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["你好世界"], query=True)
    hybrid = eng.encode_hybrid(["你好"], sparse=True, colbert=True, return_tensors="np")

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1)
```

### CLI 与 HTTP 服务

```bash
vjet encode --model ./bge-m3 --text "你好" --device cpu --local-files-only
vjet bench --model ./bge-m3 --compare-padded --local-files-only
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 --port 8000 --api-key "sk-my-secret"
```

可直接用 OpenAI 官方 Python SDK（`base_url="http://127.0.0.1:8000/v1"`）或 VJet 内置的零依赖客户端 `EmbeddingClient` 调用：

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["你好"], openai=True)
    top = client.rerank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1, return_text=True)
```

纯 CPU 无 PyTorch 的 ONNX 导出与运行步骤见 [快速上手](https://li-xiu-qi.github.io/vjet/zh/quickstart)；混合检索打分、Qwen3-Reranker 与图文多模态完整示例见 [进阶用法](https://li-xiu-qi.github.io/vjet/zh/guides)。

## Agent Skills

VJet 内置给 AI 编码助手使用的 Skill：[skills/vjet/SKILL.md](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md)。把它复制到你的项目 `.claude/skills/vjet/SKILL.md`，助手即可自动选对安装 extra、入口类与接口参数。仓内贡献者另有 `.claude/skills/` 下的 5 个工程与优化 Skill（索引见 [AGENTS.md](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md)）。

## 文档与社区

- **在线文档站**：[li-xiu-qi.github.io/vjet/zh/](https://li-xiu-qi.github.io/vjet/zh/)（[快速上手](https://li-xiu-qi.github.io/vjet/zh/quickstart) · [实战教程](https://li-xiu-qi.github.io/vjet/zh/tutorials) · [进阶用法](https://li-xiu-qi.github.io/vjet/zh/guides) · [模型矩阵](https://li-xiu-qi.github.io/vjet/zh/models) · [HTTP API](https://li-xiu-qi.github.io/vjet/zh/http-api) · [部署与调优](https://li-xiu-qi.github.io/vjet/zh/deployment) · [参数速查](https://li-xiu-qi.github.io/vjet/zh/reference) · [架构设计](https://li-xiu-qi.github.io/vjet/zh/architecture) · [基准实测](https://li-xiu-qi.github.io/vjet/zh/benchmarks)）
- **基准脚本**：[benchmarks/README.md](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/README.md) · **English**：[README.md](https://github.com/li-xiu-qi/vjet/blob/main/README.md)
- **贡献指南**：[CONTRIBUTING.md](https://github.com/li-xiu-qi/vjet/blob/main/CONTRIBUTING.md) · **许可证**：Apache-2.0（[LICENSE](https://github.com/li-xiu-qi/vjet/blob/main/LICENSE)）
