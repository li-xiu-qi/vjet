# 模型支持矩阵

按业务场景选好模型，再用对应入口类加载（全部从顶层 `from vjet import ...` 导入）。

## 按场景选模型

| 业务场景 | 推荐模型 | 入口类 | 在 VJet 上的优势 |
|---|---|---|---|
| 中英多语言混合 RAG（稠密 + 稀疏 + ColBERT） | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | `EmbeddingEngine` | `encode_hybrid` 一次前向出三路，GB10 上达 `1,058 texts/s` |
| 高质量中英文稠密向量 | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `EmbeddingEngine` | 打包 `varlen_attn` + 融合 Triton 算子，比 HF 快 `3.4x` |
| 代码检索 | [BAAI/bge-code-v1](https://huggingface.co/BAAI/bge-code-v1)、[jinaai/jina-code-embeddings-0.5b](https://huggingface.co/jinaai/jina-code-embeddings-0.5b) | `EmbeddingEngine` | Qwen2 打包路径提速 `2.46x - 2.60x` |
| 轻量纯 CPU / 端侧（无 PyTorch） | [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) | `OnnxEmbeddingEngine` | FP32 ONNX 达 `303 - 506 texts/s`，比 FastEmbed 快 `+8.4%` |
| 二阶段精排重排 | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) 或 [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | `CrossEncoderReranker` | 长度排序提速 `+54.5%`；支持指令可控的 Yes/No 打分 |
| 图文跨模态检索 | [jinaai/jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4) | `MultiModalEncoder` | 2048 维单向量或 128 维多向量，推理时切换任务 LoRA |

## 文本向量模型（`EmbeddingEngine`）

| 模型 / 系列 | `model_type` | 池化与注意力 | 稀疏 / ColBERT | CUDA 执行路径 | 精度与说明 |
|---|---|---|---|---|---|
| `BAAI/bge-m3` | `xlm-roberta` | CLS，双向 | 均支持 | 双向 `varlen_attn` | `min_cos=0.9999585` |
| `Qwen/Qwen3-Embedding-0.6B` | `qwen3` | Last token，因果 | - | 因果 `varlen_attn` + Triton | `min_cos=0.9999934` |
| `BAAI/bge-code-v1`, `jinaai/jina-code-embeddings-0.5b` | `qwen2` | Last token，因果 | - | 因果 `varlen_attn` | 比 padded 快 `2.46x / 2.60x` |
| `bge-base-zh-v1.5`, `bge-small-zh-v1.5`, BERT/MPNet | `bert` / `mpnet` | Mean/CLS（`1_Pooling`） | 可选头权重 | 按长度排序 padded | `min_cos > 0.999999` |
| `gte-modernbert-base`, `modernbert-embed-base` | `modernbert` | Mean/CLS（`1_Pooling`） | - | 按长度排序 padded | 内置配置 |
| `nomic-embed-text-*`, `gte-multilingual-base` | `nomic_bert` / `new` | Mean/CLS（`1_Pooling`） | - | 按长度排序 padded | 内置配置 |
| `google/embeddinggemma-300m` / Gemma 系列 | `gemma3_text` / `gemma2` / `gemma` | Mean / `1_Pooling`（bf16） | - | 按长度排序 padded | 受限仓库需 HF token |
| `jina-embeddings-v5-text-small` / `nano` | `jina_embeddings_v5` | Last token | - | 按长度排序 padded | `min_cos=0.9999983` |
| `jina-embeddings-v3` | `xlm-roberta`（`auto_map`） | Mean（bf16） | - | 按长度排序 padded | 自动启用 `trust_remote_code` |

**支持扩展任意 Hugging Face 向量模型**：带标准 `1_Pooling/config.json` 的模型开箱即跑；如需接入自定义架构或 CUDA 打包加速，直接调用 `register_profile_builder` 和 `register_packed_adapter`（见 [进阶用法](./guides.md#4-扩展自定义模型与-packed-适配器)）。

## 重排模型（`CrossEncoderReranker`）

| 架构类型 | 代表模型 | `score()` 返回值 | 说明 |
|---|---|---|---|
| 序列分类（`num_labels=1`） | `BAAI/bge-reranker-v2-m3`, ModernBERT rerankers | 原始回归 logit | 与 HF 误差 `0.0`；按长度排序提速 `+54.5%` |
| 因果语言模型 Yes/No（`ForCausalLM`） | `Qwen/Qwen3-Reranker-0.6B` 等 Qwen3-Reranker 系列 | `[0, 1]` 区间 `P(yes)` 概率 | 自动套用官方 `chat_template`、自定义 `instruction` 与左填充 |

## 多模态模型（`MultiModalEncoder`）

| 模型 | 能力 | 精度 |
|---|---|---|
| `jinaai/jina-embeddings-v4` | 文本与图像单向量（2048 维，支持 `truncate_dim` 截断）或原生 128 维多向量（`multi_vector=True`）；推理时动态切换任务 LoRA（`retrieval`、`text-matching`、`code`） | 文本 `0.99999994`，图像 `1.0` |
