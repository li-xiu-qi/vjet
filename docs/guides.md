# Task Guides

Practical recipes for building high-recall RAG pipelines, instruction-steered reranking, multimodal search, and custom model extensions with VJet.

## 1. One-pass hybrid retrieval (Dense + Sparse + ColBERT)

Dense embeddings capture semantic meaning, but often miss exact product IDs, error codes, or rare names. With `BAAI/bge-m3`, `encode_hybrid` computes **dense, sparse lexical weights, and ColBERT token vectors in one forward pass**, so you get full hybrid recall without running three models:

```python
import torch
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score
from vjet.sparse import sparse_dot

docs = [
    "VJet runs packed varlen attention on CUDA with fused Triton kernels.",
    "Sourdough bread needs flour, water, salt, and fermentation time.",
]

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    q = eng.encode_hybrid(
        ["how does vjet accelerate cuda"],
        query=True,
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="pt",
    )
    d = eng.encode_hybrid(
        docs,
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="pt",
    )

for i, _ in enumerate(docs):
    dense_sim = float(torch.dot(q["dense"][0], d["dense"][i]))
    lex_sim = sparse_dot(q["sparse"][0], d["sparse"][i])
    colbert_sim = maxsim_score(q["colbert"][0], d["colbert"][i])
    print(f"doc {i}: dense={dense_sim:.4f} sparse={lex_sim:.4f} colbert={colbert_sim:.4f}")
```

Pass `return_tensors="pt"` when feeding ColBERT vectors into `maxsim_score` / `maxsim_scores`, or `return_tensors="np"` when writing vectors directly to a vector database (`2.22x` faster than Python float lists).

## 2. Instruction-steered reranking (`Qwen3-Reranker`)

When retrieval relevance depends on domain rules (e.g., legal clauses, code docs, or customer support policies), `Qwen/Qwen3-Reranker-0.6B` lets you steer ranking with a natural-language `instruction` and outputs calibrated `[0, 1]` `P(yes)` probabilities:

```python
from vjet import CrossEncoderReranker

docs = [
    "VJet supports OpenAI /v1/embeddings, TEI /embed, and Cohere /v1/rerank.",
    "Python 3.10 introduced structural pattern matching.",
]

with CrossEncoderReranker(
    "Qwen/Qwen3-Reranker-0.6B",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank(
        "Which HTTP protocols does VJet support?",
        docs,
        top_k=2,
        instruction="Retrieve passages that directly answer the technical question",
    )
    # [{"index": 0, "score": 0.99...}, {"index": 1, "score": 0.00...}]
```

`CrossEncoderReranker` automatically detects `ForCausalLM` rerankers and configures their official `chat_template`, left padding, and left truncation.

## 3. Multimodal text & image search (`jina-embeddings-v4`)

Index diagrams, screenshots, and product photos alongside text in the same vector space (`pip install -e ".[torch,multimodal]"`), and switch task LoRA adapters (`"retrieval"`, `"text-matching"`, `"code"`) on the fly without reloading weights:

```python
from PIL import Image
from vjet import MultiModalEncoder

img = Image.open("diagram.png").convert("RGB")

with MultiModalEncoder(
    "jinaai/jina-embeddings-v4",
    device="cuda",
    dtype="bfloat16",
    task="retrieval",
) as mm:
    # Single-vector (2048-d, optionally truncated via Matryoshka truncate_dim)
    text_vecs = mm.encode_text(["vector inference architecture"], truncate_dim=512)
    img_vecs = mm.encode_images([img], truncate_dim=512)

    # Native 128-d token multi-vectors for fine-grained late interaction
    img_multi = mm.encode_images([img], multi_vector=True)

    # Switch task LoRA adapter at inference time
    code_vecs = mm.encode_text(["def encode_hybrid(): ..."], task="code")
```

## 4. Registering a custom model or packed adapter

Plug in proprietary or newly released Hugging Face architectures without forking VJet:

```python
from vjet import ModelProfile, register_profile_builder

def build_my_model(
    config, name, st_config, pooling_config, max_length, dtype, trust_remote_code
):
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

To enable CUDA packed `varlen_attn` on a new architecture, also register a `PackedAdapter` via `register_packed_adapter(name, adapter)`.

### Thin base protocols, `.capabilities`, and multimodal adapters

Write backend-agnostic application code against VJet's three zero-dependency `Protocol` interfaces (`BaseEmbedder`, `BaseReranker`, `BaseMultimodalEncoder`) and inspect model-specific features at runtime through `.capabilities`:

```python
from vjet import BaseEmbedder, MultimodalAdapter, register_multimodal_adapter

def index_texts(embedder: BaseEmbedder, texts: list[str]):
    caps = embedder.capabilities
    if caps.sparse:
        return embedder.encode_hybrid(texts, dense=True, sparse=True, return_tensors="np")
    return {"dense": embedder.encode(texts, output_dimension=512, return_tensors="np")}

# Plug in a new multimodal model family without modifying MultiModalEncoder
register_multimodal_adapter(
    "my-vl-embed",
    MultimodalAdapter(
        name="my-vl-embed",
        model_patterns=("my-vl-embed",),
        supports_task_lora=False,
        supports_multi_vector=True,
        supports_matryoshka=True,
    ),
)
```

## 5. Pairing VJet with OpenAI SDK and vector databases (RAG)

VJet acts as the high-throughput embedding and reranking compute layer in front of vector databases like **Milvus** and **Qdrant**.

### Drop-in OpenAI SDK (compatible with LangChain & LlamaIndex)

Start `vjet serve`, then point any OpenAI-compatible client at `http://127.0.0.1:8000/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-my-secret")
resp = client.embeddings.create(
    model="bge-m3",
    input=["VJet pairs with Milvus and Qdrant"],
)
vec = resp.data[0].embedding  # ready to insert into your vector DB
```

### Two-stage hybrid RAG pipeline

1. **Ingest**: call `encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")` (or `POST /embed`) to generate dense + sparse vectors in one pass and upsert into Milvus or Qdrant.
2. **Retrieve**: fetch top-50 candidates from your vector DB.
3. **Rerank**: pass those 50 candidates to `CrossEncoderReranker.rank(query, candidates, top_k=5)` (or `POST /v1/rerank`) to boost top-5 precision.

## 6. Using VJet with AI coding assistants

Copy [`skills/vjet/SKILL.md`](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md) into `.claude/skills/vjet/SKILL.md` in your project so your coding assistant automatically uses the right install extras, entry points, and HTTP/Python schemas. Contributors working inside VJet have five engineering skills under `.claude/skills/`, indexed in [`AGENTS.md`](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md).
