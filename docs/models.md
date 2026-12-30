# Model Coverage

Pick the right model for your workload, then load it through the matching VJet entry point (`from vjet import ...`).

## Recommended models by use case

| Use case | Recommended model | Entry point | Why it shines on VJet |
|---|---|---|---|
| Multilingual hybrid RAG (dense + sparse + ColBERT) | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | `EmbeddingEngine` | One-pass `encode_hybrid`, `1,058 texts/s` packed on GB10 |
| High-quality dense embeddings (CN/EN) | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `EmbeddingEngine` | Packed `varlen_attn` + fused Triton kernels: `3.4x` faster than HF |
| Code retrieval | [BAAI/bge-code-v1](https://huggingface.co/BAAI/bge-code-v1), [jinaai/jina-code-embeddings-0.5b](https://huggingface.co/jinaai/jina-code-embeddings-0.5b) | `EmbeddingEngine` | `2.46x - 2.60x` packed Qwen2 speedup |
| Lightweight CPU / edge (zero PyTorch) | [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) | `OnnxEmbeddingEngine` | `303 - 506 texts/s` FP32 ONNX, `+8.4%` faster than FastEmbed |
| Second-stage reranking | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) or [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | `CrossEncoderReranker` | Length sorting `+54.5%`; supports instruction-steered Yes/No scoring |
| Text + image retrieval | [jinaai/jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4) | `MultiModalEncoder` | 2048-d single vectors or 128-d multi-vectors with runtime task LoRA |

## Text embedding models (`EmbeddingEngine`)

| Model / family | `model_type` | Pooling & attention | Sparse / ColBERT | CUDA execution | Parity / Notes |
|---|---|---|---|---|---|
| `BAAI/bge-m3` | `xlm-roberta` | CLS, bidirectional | Both | Bidirectional `varlen_attn` | `min_cos=0.9999585` |
| `Qwen/Qwen3-Embedding-0.6B` | `qwen3` | Last token, causal | - | Causal `varlen_attn` + Triton | `min_cos=0.9999934` |
| `BAAI/bge-code-v1`, `jinaai/jina-code-embeddings-0.5b` | `qwen2` | Last token, causal | - | Causal `varlen_attn` | `2.46x / 2.60x` vs padded |
| `bge-base-zh-v1.5`, `bge-small-zh-v1.5`, BERT/MPNet | `bert` / `mpnet` | Mean/CLS (`1_Pooling`) | Optional heads | Length-sorted padded | `min_cos > 0.999999` |
| `gte-modernbert-base`, `modernbert-embed-base` | `modernbert` | Mean/CLS (`1_Pooling`) | - | Length-sorted padded | Built-in profile |
| `nomic-embed-text-*`, `gte-multilingual-base` | `nomic_bert` / `new` | Mean/CLS (`1_Pooling`) | - | Length-sorted padded | Built-in profile |
| `google/embeddinggemma-300m` / Gemma family | `gemma3_text` / `gemma2` / `gemma` | Mean / `1_Pooling` (bf16) | - | Length-sorted padded | Gated HF repo (HF token) |
| `jina-embeddings-v5-text-small` / `nano` | `jina_embeddings_v5` | Last token | - | Length-sorted padded | `min_cos=0.9999983` |
| `jina-embeddings-v3` | `xlm-roberta` (`auto_map`) | Mean (bf16) | - | Length-sorted padded | Auto `trust_remote_code` |

**Extensible to any Hugging Face encoder**: models with a standard `1_Pooling/config.json` run out of the box even if their `model_type` is unlisted. For custom architectures or packed CUDA acceleration, register them directly with `register_profile_builder` and `register_packed_adapter` (see [Task Guides](./guides.md#4-registering-a-custom-model-or-packed-adapter)).

## Reranking models (`CrossEncoderReranker`)

| Architecture | Representative models | Output of `score()` | Notes |
|---|---|---|---|
| Sequence classification (`num_labels=1`) | `BAAI/bge-reranker-v2-m3`, ModernBERT rerankers | Raw regression logits | Exact `0.0` diff vs HF; length sorting `+54.5%` |
| CausalLM Yes/No (`ForCausalLM`) | `Qwen/Qwen3-Reranker-0.6B` and Qwen3-Reranker family | `P(yes)` probability in `[0, 1]` | Official `chat_template`, custom `instruction`, left padding |

## Multimodal models (`MultiModalEncoder`)

| Model | Capabilities | Parity |
|---|---|---|
| `jinaai/jina-embeddings-v4` | Text & image single-vectors (2048-d, Matryoshka `truncate_dim`) or native 128-d multi-vectors (`multi_vector=True`); runtime task LoRA switching (`retrieval`, `text-matching`, `code`) | Text `0.99999994`, image `1.0` vs official |
