# Task Guides

End-to-end recipes for multi-vector retrieval, CausalLM reranking, multimodal encoding, custom model registration, and AI coding assistant integration.

## 1. Hybrid dense + sparse + ColBERT retrieval

On models that ship sparse and ColBERT projection weights (such as `BAAI/bge-m3`), `encode_hybrid` computes all three representations in a single backbone forward pass. You can score sparse weights directly with `vjet.sparse.sparse_dot` and ColBERT token vectors with `vjet.colbert.maxsim_score`:

```python
import torch
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score
from vjet.sparse import sparse_dot

docs = [
    "VJet runs packed varlen attention on CUDA with fused Triton kernels.",
    "Sourdough bread needs flour, water, salt, and fermentation time.",
]

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    q = eng.encode_hybrid(["how does vjet accelerate cuda"], query=True, dense=True, sparse=True, colbert=True, return_tensors="pt")
    d = eng.encode_hybrid(docs, dense=True, sparse=True, colbert=True, return_tensors="pt")

for i, text in enumerate(docs):
    dense_sim = float(torch.dot(q["dense"][0], d["dense"][i]))
    lex_sim = sparse_dot(q["sparse"][0], d["sparse"][i])
    colbert_sim = maxsim_score(q["colbert"][0], d["colbert"][i])
    print(f"doc {i}: dense={dense_sim:.4f}  sparse={lex_sim:.4f}  colbert={colbert_sim:.4f}")
```

Notes:
- Pass `return_tensors="pt"` when feeding ColBERT outputs into `maxsim_score` / `maxsim_scores`, since those helpers operate on PyTorch tensors.
- If `sparse_linear.pt` or `colbert_linear.pt` lives outside the model directory, pass `sparse_weight_path="..."` or `colbert_weight_path="..."` to `EmbeddingEngine`.

## 2. CausalLM Yes/No reranking (`Qwen3-Reranker`)

`CrossEncoderReranker` automatically detects `ForCausalLM` rerankers like `Qwen/Qwen3-Reranker-0.6B`, applies left padding, left truncation, and the model's official `chat_template`, and returns `P(yes)` probabilities in `[0, 1]`.

You can customize the retrieval instruction per call:

```python
from vjet import CrossEncoderReranker

docs = [
    "VJet supports OpenAI /v1/embeddings, TEI /embed, and Cohere /v1/rerank.",
    "Python 3.10 introduced structural pattern matching.",
]

with CrossEncoderReranker("Qwen/Qwen3-Reranker-0.6B", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank(
        "Which HTTP protocols does VJet support?",
        docs,
        top_k=2,
        instruction="Given a technical question, retrieve passages that answer it accurately",
    )
    # ranked: [{"index": 0, "score": 0.99...}, {"index": 1, "score": 0.00...}]
```

Contrast with sequence-classification rerankers (`BAAI/bge-reranker-v2-m3`): those ignore `instruction` and return raw unbounded regression logits (which can be negative or greater than 1).

## 3. Multimodal text and image embeddings (`jina-embeddings-v4`)

Install the multimodal extra first (`pip install -e ".[torch,multimodal]"`). `MultiModalEncoder` accepts PIL images (or file paths / inputs supported by the model processor) and lets you switch task LoRA adapters (`"retrieval"`, `"text-matching"`, `"code"`) without reloading weights:

```python
from PIL import Image
from vjet import MultiModalEncoder

img = Image.open("diagram.png").convert("RGB")

with MultiModalEncoder("jinaai/jina-embeddings-v4", device="cuda", dtype="bfloat16", task="retrieval") as mm:
    # Single-vector (2048-d, optionally truncated via Matryoshka truncate_dim)
    text_vecs = mm.encode_text(["architecture diagram of vector engine"], truncate_dim=512)
    img_vecs = mm.encode_images([img], truncate_dim=512)

    # Native 128-d token multi-vectors for late interaction
    img_multi = mm.encode_images([img], multi_vector=True)

    # Switch task LoRA adapter at inference time
    code_vecs = mm.encode_text(["def encode_hybrid(): ..."], task="code")
```

Note: `MultiModalEncoder` defaults to `local_files_only=False` and `trust_remote_code=True`. Audio and video inputs are not supported.

## 4. Registering a custom model or packed adapter

You do not need to edit VJet's core engine to add a custom Hugging Face `model_type`. Register a `ModelProfile` builder (and optionally a `PackedAdapter` for CUDA `varlen_attn`) before constructing `EmbeddingEngine`:

```python
from vjet import ModelProfile, PackedAdapter, register_packed_adapter, register_profile_builder

def build_my_model(config, name, st_config, pooling_config, max_length, dtype, trust_remote_code):
    return ModelProfile(
        name=name,
        family="my_model",
        model_type="my_model",
        pooling="mean",
        normalize=True,
        dtype=dtype or "float16",
        max_length=max_length,
        trust_remote_code=trust_remote_code,
    )

register_profile_builder("my_model", build_my_model)
```

If your model directory already contains a standard `1_Pooling/config.json`, `EmbeddingEngine` automatically falls back to a generic padded profile even without calling `register_profile_builder`.

For contributors adding packed varlen execution, call `register_packed_adapter(name, PackedAdapter(...))` with a `forward_pack(model, tokenizer, id_lists, *, use_fused_rotary=..., max_tokens=...)` function returning `(total_tokens, hidden_dim)`.

## 5. Pairing VJet with OpenAI SDK and vector databases (RAG)

VJet does not replace vector databases like Milvus or Qdrant; it serves as their lightweight embedding and reranking compute layer.

### Drop-in OpenAI SDK (works with LangChain / LlamaIndex too)

Start `vjet serve`, then point any OpenAI-compatible client at `http://127.0.0.1:8000/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-my-secret")
resp = client.embeddings.create(model="bge-m3", input=["VJet pairs with Milvus and Qdrant"])
vec = resp.data[0].embedding  # list[float], ready to insert into your vector DB
```

### Typical two-stage hybrid RAG flow

1. **Ingest**: call `EmbeddingEngine.encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")` (or `POST /embed`) to compute dense and sparse vectors in one pass and store them in Milvus / Qdrant.
2. **Retrieve**: query your vector database for the top-50 candidates.
3. **Rerank**: pass the top-50 candidates to `CrossEncoderReranker.rank(query, candidates, top_k=5)` (or `POST /v1/rerank`) for final precision.

## 6. Using VJet with AI coding assistants

VJet ships a dedicated agent skill at [`skills/vjet/SKILL.md`](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md). Copy it into your own project's `.claude/skills/vjet/SKILL.md` (or pass the path directly to your coding assistant) so the assistant automatically uses the right extras, entry points, return shapes, and `rerank` parameter names (`documents` / `top_k` in Python vs `texts` / `top_n` in HTTP).

Contributors working inside the VJet repository also have five engineering and optimization skills under `.claude/skills/`, indexed in [`AGENTS.md`](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md).
