# Model Coverage

Different families use different entry points: `EmbeddingEngine` (and `st_compat.SentenceEncoder`) for text encoders, `CrossEncoderReranker` for cross-encoder / causal rerankers, and `MultiModalEncoder` for text+image models. They are not interchangeable. All of them plus `OnnxEmbeddingEngine`, `OnnxReranker`, `EmbeddingClient` and `HybridOutput` are importable from top-level `vjet` (`from vjet import ...`); see [Quickstart](./quickstart.md#2-choose-an-entry-point) for a selection table.

## Text backbone models (`EmbeddingEngine`)

| Model / family | `model_type` | Pooling & attention | Sparse | ColBERT | Packed varlen on CUDA | Verification |
|---|---|---|---|---|---|---|
| `BAAI/bge-m3` | `xlm-roberta` | CLS, bidirectional | Yes (`sparse_linear.pt` or `sparse_weight_path`) | Yes (`colbert_linear.pt` or `colbert_weight_path`) | Bidirectional `varlen_attn` | Verified on CUDA (GB10) and ROCm (8060S); dense `min_cos=0.9999585` |
| Other CLS-pooled XLM-RoBERTa (`jina-embeddings-v3` uses padded because of remote code / mean pooling) | `xlm-roberta` | CLS/mean from `1_Pooling/config.json` | With head weights | With head weights | Only when `pooling == "cls"` and `trust_remote_code=False` | Profile supported; packed requires CLS |
| `Qwen/Qwen3-Embedding-0.6B` | `qwen3` | Last token, causal | No | No | Causal `varlen_attn` + Triton RMSNorm/rotary/SwiGLU | Verified on CUDA (`min_cos=0.9999934`) |
| `BAAI/bge-code-v1`, `jinaai/jina-code-embeddings-0.5b` | `qwen2` | Last token, causal | No | No | Causal `varlen_attn` via `qwen2` `PackedAdapter` | Verified on CUDA: 2.46x / 2.60x vs padded |
| `gte-modernbert-base`, `modernbert-embed-base` | `modernbert` | Mean/CLS from `1_Pooling` | No | No | Length-sorted padded | Profile registered & unit tested |
| `nomic-embed-text-*`, `gte-multilingual-base` | `nomic_bert` / `new` | Mean/CLS from `1_Pooling` | No | No | Length-sorted padded | Profile registered & unit tested |
| `bge-base-zh-v1.5`, `bge-small-zh-v1.5` and other BERT/MPNet encoders | `bert` / `mpnet` | Mean/CLS from `1_Pooling` | With head weights | With head weights | Padded path (no BERT `PackedAdapter` yet) | Verified on CUDA (`min_cos > 0.999999`) |
| Google `embeddinggemma-300m` / Gemma family | `gemma3_text` / `gemma2` / `gemma` | Mean or per `1_Pooling`, bf16 default | No | No | Length-sorted padded | Unit tested (gated HF checkpoint needs HF token) |
| `jina-embeddings-v5-text-small` / `nano` | `jina_embeddings_v5` | Last token (`trust_remote_code` auto-detected) | No | No | Length-sorted padded | Verified vs official `model.encode`: `0.9999983` / `0.9999984` |
| `jina-embeddings-v3` | `xlm-roberta` (`auto_map`) | Mean, bf16 default (`trust_remote_code` auto-detected) | No | No | Length-sorted padded | Remote-code auto-detection verified |

Registered `model_type` builders in `profiles.py`: `xlm-roberta`, `bert`, `mpnet`, `qwen3`, `qwen2`, `gemma3_text`, `gemma2`, `gemma`, `jina_embeddings_v5`, `modernbert`, `nomic_bert`, `new`.

**Fallback rule (exact):** an unlisted `model_type` does **not** always raise. If the model directory provides `1_Pooling/config.json` (`pooling_config`), `profile_from_config` builds a generic `ModelProfile` with `family="generic"` and runs it on the padded path. `profile_from_config` raises `ValueError("Unsupported model_type: ...")` only when neither a registered builder nor `1_Pooling` metadata exists. Cross-encoder checkpoints should go through `CrossEncoderReranker`, not `EmbeddingEngine`.

### Prefixes, tokenization and head weights

- `query=True` applies `profile.query_prefix` (`config_sentence_transformers.json` `prompts.query` or model default); `prompt="..."` overrides it explicitly.
- Padded path tokenizes with right padding and sorts by string length (`length_sorted_indices`) when batch count exceeds `batch_size`, restoring original input order. Packed path tokenizes without padding, groups under `max_tokens` and `batch_size`, and restores order per head.
- Optional head resolution order: explicit `sparse_weight_path` / `colbert_weight_path` → file inside local model dir (`sparse_linear.pt`, `colbert_linear.pt`) → Hub download (only when `model` is a Hub repo id, honoring `local_files_only`). Missing heads never block `encode()`; calling `encode_sparse()` / `encode_colbert()` without the head raises `ValueError`.

## Reranking (`CrossEncoderReranker`)

| Model type | Examples | Output of `score()` | Verification |
|---|---|---|---|
| Sequence classification (`num_labels=1`) | `BAAI/bge-reranker-v2-m3`, ModernBERT rerankers | Raw regression logits | Exact `max_abs_diff=0.0` vs HF on CUDA & ROCm; length sorting +54.5% throughput |
| CausalLM Yes/No (`ForCausalLM` architecture) | `Qwen/Qwen3-Reranker-0.6B` and Qwen3-Reranker family | `P(yes)` softmax probability in `[0, 1]` using official chat template, left padding, left truncation | Auto-detected from `architectures` (`ForCausalLM` without `ForSequenceClassification`) |

## Multimodal (`MultiModalEncoder`)

| Model | Capabilities | Verification |
|---|---|---|
| `jinaai/jina-embeddings-v4` | Text & image single-vectors (2048-d) or native 128-d multi-vectors (`multi_vector=True`); inference-time task LoRA switching (`retrieval`, `text-matching`, `code`); `truncate_dim` | Text cosine `0.99999994` vs official `encode_text`, image `1.0` vs `encode_image` (bf16, CUDA) |

Requires `trust_remote_code=True` (set internally) and `peft` (`pip install -e ".[torch,multimodal]"`). Audio and video are not supported.
