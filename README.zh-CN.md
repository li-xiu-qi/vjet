<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/logo.svg" alt="VJet Logo" width="320" />
</p>

<p align="center">
  <strong>像库一样轻，像引擎一样快——只为向量推理而生。</strong>
</p>

<p align="center">
  <a href="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml"><img src="https://github.com/li-xiu-qi/vjet/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20ONNX-10B981.svg" alt="Backends: CUDA | ROCm | ONNX" />
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/README.md"><img src="https://img.shields.io/badge/README-English-0EA5E9.svg" alt="English" /></a>
</p>

**VJet** 是一个轻量的多范式向量推理引擎：稠密向量、稀疏词权重、ColBERT 多向量、交叉编码器与因果 Yes/No 重排、多模态向量，统一收进一个 Python 库、命令行与兼容 OpenAI / TEI / Cohere 协议的 HTTP 服务里。

- **不背重型生成引擎包袱，照样快**：在 RTX Spark (GB10) 上 HTTP 吞吐超 TEI **+36% 到 +67%**；在 x86 RTX 3080 上 BGE-M3 超 **vLLM 0.36.0 达 +8.0%**，Qwen3-0.6B 与 vLLM 同级，但**冷启动快约 6 倍**、PyTorch 显存仅 **1.3–1.5 GB**；CPU ONNX FP32 超 **FastEmbed 0.10.0 达 +8.4%**。
- **跨硬件**：NVIDIA CUDA（packed `varlen_attn` + 融合 Triton 算子）、AMD ROCm（自动回退长度排序 padded + AOTriton）、零 PyTorch 运行时的 **ONNX Runtime**（CPU / DirectML / GPU）。
- **数据诚实**：所有基准都同时报告相对 Hugging Face 的最差余弦相似度（`min_cos_vs_hf`），不只报吞吐和均值。

我只做**把向量与相关性分数算快**这件事——不做向量数据库、ANN/PLAID 索引、检索编排、模型训练或文本生成。

## 能力边界

1. **稠密 + 稀疏 + ColBERT 文本向量**：`EmbeddingEngine` 支持 BGE、Qwen3-Embedding、Jina v5、ModernBERT、Nomic/GTE、Gemma/EmbeddingGemma 等；`encode_hybrid` 一次前向同时出三路向量，支持 `return_tensors="np"|"pt"` 直达张量。从 Sentence-Transformers 迁移的用户可直接使用兼容封装 `SentenceEncoder`（`encode(..., convert_to_numpy=...)` / `similarity(...)`）。主要类统一从顶层 `from vjet import ...` 导入。完整适配矩阵见 [docs/models.md](https://github.com/li-xiu-qi/vjet/blob/main/docs/models.md)。
2. **重排（Rerank）**：`CrossEncoderReranker` 自动区分序列分类模型（`bge-reranker-v2-m3`，logits 与 HF 误差 `0.0`）与因果语言模型重排器（`Qwen3-Reranker` 官方 `chat_template`、左 padding、左截断，返回 `P(yes)` 概率）。
3. **多模态向量**：`MultiModalEncoder` 基于 `jina-embeddings-v4` 支持文本/图像单向量（2048 维）与原生 128 维多向量及任务 LoRA 切换。

## 安装

要求 Python >= 3.10。GPU 使用请先安装匹配 CUDA/ROCm 的 PyTorch 轮子，然后：

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# 文本向量 + 重排
pip install -e ".[torch]"

# 推荐：Triton 算子 + HTTP orjson + ONNX CPU/DirectML
pip install -e ".[torch,kernels,http,onnx]"
```

- 目前尚未发布到 PyPI，请从源码安装。
- 基础 `import vjet` 采用懒加载，**零第三方强制依赖**。
- ONNX 推理只需 `.[onnx]`（`onnxruntime`、`tokenizers`、`numpy`），有 `tokenizer.json` 时**不需要 `torch` 和 `transformers`**；导出 ONNX 需要 `.[export]`。
- `EmbeddingEngine` 和 `CrossEncoderReranker` 默认 `local_files_only=True`；下载 Hub 模型需传 `local_files_only=False`。CLI 默认 `local_files_only=False`（传 `--local-files-only` 可关闭联网）。

## 快速上手

所有引擎与重排器都支持 `with` 上下文管理（退出时自动 `close()`）。PyTorch 引擎在纯 CPU 机器上传 `device="cpu"`，也可直接用下方零 PyTorch 的 ONNX CPU 路径。

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["hello world"], query=True)   # 默认 list[list[float]]；return_tensors="np"|"pt" 直接返回数组/张量
    sparse = eng.encode_sparse(["hello world"], query=True)  # list[dict[int, float]]，{token_id: weight}
    both = eng.encode_hybrid(["hello"], sparse=True, colbert=True, return_tensors="np")  # 键为 dense / sparse / colbert

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    # 返回 [{"index": int, "score": float}] 按分数降序；分类模型的 score 为原始 logit
    ranked = rr.rank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1)
```

纯 CPU、无 PyTorch（先执行 `pip install -e ".[onnx]"`）。`OnnxEmbeddingEngine` 接收的是包含 `model.onnx` 与 `tokenizer.json` 的**本地目录**（不是 Hub 仓库名）。先在一个装了 `[export]` 的环境（含 PyTorch）里导出一次：

```python
# 在 .[export] 环境里运行一次（需要 torch）
from vjet import export_onnx_model

export_onnx_model("./bge-m3", "./bge-m3-onnx")
```

再到只装 `.[onnx]` 的纯 CPU 环境里跑推理（不需要 PyTorch）：

```python
from vjet import OnnxEmbeddingEngine

with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["你好"], return_tensors="np")
```

同一个 ONNX 目录也可以直接用命令行跑（不用写 `--backend`，`auto` 会自动识别纯 ONNX 目录）。`serve` 请在单独终端里启动：

```bash
vjet encode --model ./bge-m3-onnx --text "你好" --device cpu --local-files-only
vjet serve --model ./bge-m3-onnx --port 8000 --device cpu
```
命令行说明：`vjet encode` 和 `vjet serve` 的 `--device` 默认是 `cuda`（纯 CPU 机器请加 `--device cpu`）。三个子命令都支持 `--backend auto|torch|onnx`。

## CLI 与 HTTP 服务

```bash
vjet encode --model /path/to/bge-m3 --text "你好" --device cpu --local-files-only

vjet rerank --model /path/to/bge-reranker-v2-m3 --query "什么是 vjet" \
  --doc "vjet 是向量引擎" --doc "红烧肉做法" --top-k 1 --device cpu --local-files-only

vjet serve --model /path/to/bge-m3 --host 0.0.0.0 --port 8000 \
  --rerank-model /path/to/bge-reranker-v2-m3 --api-key "sk-my-secret"
```

服务启动后可直接验证（也可用 OpenAI 官方 SDK，设 `base_url="http://127.0.0.1:8000/v1"`）：

```bash
curl -s http://127.0.0.1:8000/v1/embeddings -H "Authorization: Bearer sk-my-secret" \
  -H "Content-Type: application/json" -d '{"input": "你好", "model": "default"}'
```

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["你好"], openai=True)  # list[list[float]]
    top = client.rerank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1, return_text=True)
```

`client.rerank` 要求服务端启动时带上了 `--rerank-model`（否则服务端返回 `reranking not available`，客户端抛 `RuntimeError`）。

`vjet serve` 基于 Python 标准库 HTTP/1.1 keep-alive（可选 `orjson` 加速），提供 OpenAI `/v1/embeddings`、TEI `/embed` 与 `/rerank`、Cohere/Jina `/v1/rerank` 以及 `/health`、`/info`、`/metrics`、`/v1/models`。接口细节见 [docs/http-api.md](https://github.com/li-xiu-qi/vjet/blob/main/docs/http-api.md)。

## AI 编码助手

VJet 内置了给编码助手使用的 Skill 文件：[skills/vjet/SKILL.md](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md)，教助手用对安装 extra、入口参数、返回结构，以及 Python 与 HTTP 接口里不同的 `rerank` 参数名（`documents` / `top_k` 对应 `texts` / `top_n`）。

把它复制到你自己项目的 `.claude/skills/vjet/SKILL.md`（或直接把文件路径交给编码助手阅读）即可，不需要把整个 VJet 仓库源码放进你的项目。在 VJet 仓库内部做开发的贡献者，另有 `.claude/skills/` 下的 5 个工程与性能优化 Skill（索引见 [AGENTS.md](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md)）。

## 文档与基准

- **在线文档站（VitePress）**：[li-xiu-qi.github.io/vjet](https://li-xiu-qi.github.io/vjet/) · [架构](https://github.com/li-xiu-qi/vjet/blob/main/docs/architecture.md) · [模型矩阵](https://github.com/li-xiu-qi/vjet/blob/main/docs/models.md) · [基准实测](https://github.com/li-xiu-qi/vjet/blob/main/docs/benchmarks.md)
- **基准脚本**：[benchmarks/README.md](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/README.md) · **贡献指南**：[CONTRIBUTING.md](https://github.com/li-xiu-qi/vjet/blob/main/CONTRIBUTING.md) · **许可证**：Apache-2.0
