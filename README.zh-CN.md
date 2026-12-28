<p align="center">
  <img src="https://raw.githubusercontent.com/li-xiu-qi/vjet/main/docs/public/logo.svg" alt="VJet Logo" width="320" />
</p>

<p align="center">
  <strong>像普通 Python 库一样轻，跑出推理引擎的速度。</strong>
</p>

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
  <a href="https://li-xiu-qi.github.io/vjet/zh/benchmarks">基准实测</a> &nbsp;·&nbsp;
  <a href="https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md">Agent Skill</a>
</p>

vLLM、SGLang 这类通用大模型引擎主要面向文本生成，拿来跑向量往往要等 45 秒冷启动、占掉十几 GB 显存；Hugging Face 和 Sentence-Transformers 导入省事，但在变长批量推理上速度偏慢。

**VJet** 是一个专门做向量和重排的 Python 推理引擎：像普通库一样直接 `import`，几秒启动、低显存跑出引擎级吞吐，也自带兼容 OpenAI / TEI / Cohere 协议的轻量 HTTP 服务。

## 性能概览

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

在 CPU 上，无 PyTorch 的 ONNX FP32 后端在余弦 `1.0` 下比 **FastEmbed 0.10 快 +8.4%**。完整数据、ROCm 实测和原始 JSON 日志见 [基准实测](https://li-xiu-qi.github.io/vjet/zh/benchmarks)。

## 功能一览

| 功能 | 入口类 | 说明 |
|---|---|---|
| 稠密、稀疏与 ColBERT 向量 | `EmbeddingEngine`, `SentenceEncoder` | CUDA 上通过打包 `varlen_attn` 和融合 Triton 算子加速，`encode_hybrid` 一次前向同时算完三种向量；提供 Sentence-Transformers 兼容封装 |
| 文档重排 | `CrossEncoderReranker` | 支持常规交叉编码器（`bge-reranker-v2-m3`，与 HF 误差 `0.0`）和因果 Yes/No 重排（`Qwen3-Reranker`） |
| 图文多模态 | `MultiModalEncoder` | 支持 `jina-embeddings-v4` 图文单向量与多向量，可按任务切换 LoRA |
| 纯 CPU / 无 PyTorch | `OnnxEmbeddingEngine`, `OnnxReranker` | 基于 `onnxruntime` 和 Rust `tokenizers`，不装 `torch` 和 `transformers` 也能运行 |

VJet 只负责向量计算和重排，不包含向量数据库、ANN 索引、模型训练或文本生成。完整模型列表见 [模型支持矩阵](https://li-xiu-qi.github.io/vjet/zh/models)。

## 快速上手

### 1. 安装

需要 Python 3.10+。目前还没发到 PyPI，请从源码安装（使用 GPU 请先装好对应 CUDA 或 ROCm 版本的 PyTorch）：

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# PyTorch 文本引擎（向量 + 重排）
pip install -e ".[torch]"

# 推荐：融合 Triton 算子 + HTTP orjson + ONNX CPU 支持
pip install -e ".[torch,kernels,http,onnx]"
```

基础包采用懒加载，不强制依赖任何第三方库。可选 extras：`torch`、`kernels`、`multimodal`、`http`、`onnx`、`export`。

### 2. Python 调用

所有引擎都支持 `with` 上下文管理（退出时自动 `close()`）。纯 CPU 环境传 `device="cpu"`；Python 引擎默认 `local_files_only=True`，需要从 Hugging Face 下载模型时请传 `local_files_only=False`：

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["你好世界"], query=True)                            # 默认 list[list[float]]，也支持 return_tensors="np"|"pt"
    hybrid = eng.encode_hybrid(["你好"], sparse=True, colbert=True, return_tensors="np")

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1)
    # [{"index": 0, "score": ...}]，按分数从高到低排序
```

### 3. CLI 与兼容 OpenAI 的 HTTP 服务

命令行默认 `--device cuda` 且允许联网下载（加 `--local-files-only` 可关闭联网）：

```bash
# 命令行编码或重排
vjet encode --model ./bge-m3 --text "你好" --device cpu --local-files-only
vjet rerank --model ./bge-reranker-v2-m3 --query "什么是 vjet" \
  --doc "vjet 是向量引擎" --doc "红烧肉做法" --top-k 1 --device cpu --local-files-only

# 启动兼容 OpenAI / TEI / Cohere 的 HTTP 服务（纯标准库 + 可选 orjson）
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 --port 8000 --api-key "sk-my-secret"
```

用内置的零依赖客户端 `EmbeddingClient` 调用（也可以直接用官方 `openai` Python SDK，把 `base_url` 设为 `"http://127.0.0.1:8000/v1"`）：

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["你好"], openai=True)
    top = client.rerank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1, return_text=True)
```

完整接口说明（`/v1/embeddings`、`/embed`、`/rerank`、`/v1/rerank`、`/health`、`/metrics`）见 [HTTP API 指南](https://li-xiu-qi.github.io/vjet/zh/http-api)。

### 4. 纯 CPU 无 PyTorch 运行（ONNX）

只需在装了 `.[export]` 的环境里导出一次，之后在只装 `.[onnx]` 的环境下就能脱离 PyTorch 运行：

```python
# 第一步（在 .[export] 环境执行一次）
from vjet import export_onnx_model
export_onnx_model("./bge-m3", "./bge-m3-onnx")
```

```python
# 第二步（在仅装 .[onnx] 的环境运行，无需 PyTorch）
from vjet import OnnxEmbeddingEngine
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["你好"], return_tensors="np")
```

`vjet encode` 和 `vjet serve` 也会自动识别纯 ONNX 目录（支持 `--backend auto|torch|onnx`）。

## 配合 AI 编码助手使用

VJet 自带给编码助手用的 Skill 文件：[skills/vjet/SKILL.md](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md)，让助手自动选对安装 extra、入口类、返回结构和 `rerank` 参数名。

把它复制到你自己项目的 `.claude/skills/vjet/SKILL.md`（或直接把路径交给助手）即可。在 VJet 仓内开发的贡献者，还可以用 `.claude/skills/` 下的 5 个工程与性能优化 Skill（索引见 [AGENTS.md](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md)）。

## 文档与社区

- **在线文档站**：[li-xiu-qi.github.io/vjet/zh/](https://li-xiu-qi.github.io/vjet/zh/)（[快速上手](https://li-xiu-qi.github.io/vjet/zh/quickstart) · [模型矩阵](https://li-xiu-qi.github.io/vjet/zh/models) · [HTTP API](https://li-xiu-qi.github.io/vjet/zh/http-api) · [架构设计](https://li-xiu-qi.github.io/vjet/zh/architecture) · [基准实测](https://li-xiu-qi.github.io/vjet/zh/benchmarks)）
- **基准脚本**：[benchmarks/README.md](https://github.com/li-xiu-qi/vjet/blob/main/benchmarks/README.md) · **English**：[README.md](https://github.com/li-xiu-qi/vjet/blob/main/README.md)
- **贡献指南**：[CONTRIBUTING.md](https://github.com/li-xiu-qi/vjet/blob/main/CONTRIBUTING.md) · **许可证**：Apache-2.0（[LICENSE](https://github.com/li-xiu-qi/vjet/blob/main/LICENSE)）
