# 模型支持矩阵

不同类别的模型使用不同的入口类：文本向量模型用 `EmbeddingEngine`（或 `st_compat.SentenceEncoder`），重排模型用 `CrossEncoderReranker`，图文多模态模型用 `MultiModalEncoder`，不能混用。所有类连同 `OnnxEmbeddingEngine`、`OnnxReranker`、`EmbeddingClient` 和 `HybridOutput` 均已从顶层 `vjet` 导出（`from vjet import ...`）；选型表见 [快速上手](./quickstart.md#2-选择入口类)。

## 文本向量模型（`EmbeddingEngine`）

| 模型 / 系列 | `model_type` | 池化与注意力 | 稀疏 | ColBERT | CUDA 打包 varlen | 验证状态 |
|---|---|---|---|---|---|---|
| `BAAI/bge-m3` | `xlm-roberta` | CLS，双向 | 支持（`sparse_linear.pt` 或 `sparse_weight_path`） | 支持（`colbert_linear.pt` 或 `colbert_weight_path`） | 双向 `varlen_attn` | 已在 CUDA（GB10）与 ROCm（8060S）验证；稠密 `min_cos=0.9999585` |
| 其他 CLS 池化的 XLM-RoBERTa（`jina-embeddings-v3` 因远程代码和 mean 池化走 padded） | `xlm-roberta` | 按 `1_Pooling/config.json` 选择 CLS/mean | 配置权重后支持 | 配置权重后支持 | 仅限 `pooling == "cls"` 且 `trust_remote_code=False` | Profile 已支持；packed 仅限 CLS |
| `Qwen/Qwen3-Embedding-0.6B` | `qwen3` | Last token，因果 | 否 | 否 | 因果 `varlen_attn` + Triton RMSNorm/rotary/SwiGLU | 已在 CUDA 验证（`min_cos=0.9999934`） |
| `BAAI/bge-code-v1`, `jinaai/jina-code-embeddings-0.5b` | `qwen2` | Last token，因果 | 否 | 否 | 通过 `qwen2` `PackedAdapter` 走因果 `varlen_attn` | 已在 CUDA 验证：比 padded 快 2.46x / 2.60x |
| `gte-modernbert-base`, `modernbert-embed-base` | `modernbert` | 按 `1_Pooling` 选择 mean/CLS | 否 | 否 | 按长度排序 padded | Profile 已注册并通过单测 |
| `nomic-embed-text-*`, `gte-multilingual-base` | `nomic_bert` / `new` | 按 `1_Pooling` 选择 mean/CLS | 否 | 否 | 按长度排序 padded | Profile 已注册并通过单测 |
| `bge-base-zh-v1.5`, `bge-small-zh-v1.5` 及其他 BERT/MPNet 模型 | `bert` / `mpnet` | 按 `1_Pooling` 选择 mean/CLS | 配置权重后支持 | 配置权重后支持 | padded 路径（尚无 BERT `PackedAdapter`） | 已在 CUDA 验证（`min_cos > 0.999999`） |
| Google `embeddinggemma-300m` / Gemma 系列 | `gemma3_text` / `gemma2` / `gemma` | mean 或按 `1_Pooling`，默认 bf16 | 否 | 否 | 按长度排序 padded | 已通过单测（受限权重需 HF token） |
| `jina-embeddings-v5-text-small` / `nano` | `jina_embeddings_v5` | Last token（自动识别 `trust_remote_code`） | 否 | 否 | 按长度排序 padded | 与官方 `model.encode` 余弦：`0.9999983` / `0.9999984` |
| `jina-embeddings-v3` | `xlm-roberta`（`auto_map`） | mean，默认 bf16（自动识别 `trust_remote_code`） | 否 | 否 | 按长度排序 padded | 远程代码自动识别已验证 |

`profiles.py` 已内置的 `model_type`：`xlm-roberta`、`bert`、`mpnet`、`qwen3`、`qwen2`、`gemma3_text`、`gemma2`、`gemma`、`jina_embeddings_v5`、`modernbert`、`nomic_bert`、`new`。

**未登记模型的回退逻辑**：遇到列表之外的 `model_type` 并不一定会报错。只要模型目录里有 `1_Pooling/config.json`，`profile_from_config` 就会自动生成 `family="generic"` 的通用配置并走 padded 路径；只有既没有注册过构建器、又缺少 `1_Pooling` 配置时，才会抛出 `ValueError("Unsupported model_type: ...")`。交叉编码器模型请走 `CrossEncoderReranker`，不要传给 `EmbeddingEngine`。

### 前缀、分词与稀疏/ColBERT 权重加载

- `query=True` 会自动加上 `profile.query_prefix`（优先读 `config_sentence_transformers.json` 里的 `prompts.query`，没有则用模型默认值）；传入 `prompt="..."` 可手动覆盖。
- padded 路径使用右填充，批量超过 `batch_size` 时按文本长度排序（`length_sorted_indices`），算完再还原原始顺序。packed 路径无填充打包，按 `max_tokens` 和 `batch_size` 切分，每路输出都会还原原始顺序。
- 稀疏和 ColBERT 线性头权重的查找顺序：显式传入的 `sparse_weight_path` / `colbert_weight_path` → 本地模型目录内的 `sparse_linear.pt` / `colbert_linear.pt` → 从 Hub 下载（仅当 `model` 是 Hub 仓库 ID 且允许联网时）。没有这些权重不影响 `encode()` 正常运行，但调用 `encode_sparse()` 或 `encode_colbert()` 会抛 `ValueError`。

## 重排模型（`CrossEncoderReranker`）

| 模型类型 | 示例 | `score()` 返回值 | 验证状态 |
|---|---|---|---|
| 序列分类（`num_labels=1`） | `BAAI/bge-reranker-v2-m3`, ModernBERT rerankers | 原始回归 logit | CUDA 与 ROCm 上与 HF 的 `max_abs_diff=0.0`；按长度排序吞吐 +54.5% |
| 因果语言模型 Yes/No（`ForCausalLM`） | `Qwen/Qwen3-Reranker-0.6B` 等 Qwen3-Reranker 系列 | 套用官方 chat template、左填充左截断后算出的 `P(yes)` 概率（`[0, 1]`） | 根据 `architectures` 自动识别（含 `ForCausalLM` 且不含 `ForSequenceClassification`） |

## 多模态模型（`MultiModalEncoder`）

| 模型 | 支持能力 | 验证状态 |
|---|---|---|
| `jinaai/jina-embeddings-v4` | 文本与图像单向量（2048 维）或原生 128 维多向量（`multi_vector=True`）；推理时切换任务 LoRA（`retrieval`、`text-matching`、`code`）；支持 `truncate_dim` | 与官方 `encode_text` 余弦 `0.99999994`，与 `encode_image` 为 `1.0`（bf16，CUDA） |

需要 `trust_remote_code=True`（内部自动设置）和 `peft`（`pip install -e ".[torch,multimodal]"`）。不支持音频和视频。
