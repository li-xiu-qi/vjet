# Building RAG with VJet

VJet is designed to compose cleanly: combine **dense embeddings**, **sparse lexical weights**, **ColBERT multi-vectors**, **rerankers**, and **multimodal encoders** inside one Python package or HTTP service, and pair them with any vector database (Milvus, Qdrant, pgvector) or orchestration framework (LangChain, LlamaIndex, OpenAI SDK).

## Choosing a RAG inference architecture

| RAG pattern | Inference components | Best for |
|---|---|---|
| **1. Fast Dense + Rerank** | `Qwen3-Embedding` (or `bge-m3`) + `bge-reranker-v2-m3` | General knowledge bases, drop-in upgrade over OpenAI embeddings |
| **2. One-Pass Hybrid + Rerank** | `bge-m3` `encode_hybrid(dense, sparse)` + `CrossEncoderReranker` | Enterprise docs with exact error codes, SKUs, IDs, and mixed CN/EN queries |
| **3. Coarse Dense + ColBERT MaxSim** | `bge-m3` `encode_hybrid(dense, colbert)` + `maxsim_score` | High-precision retrieval when you want to avoid loading a second reranker model |
| **4. Instruction-Steered RAG** | `EmbeddingEngine` + `Qwen3-Reranker-0.6B` | Domain-specific relevance rules (legal, code search, support triage) |
| **5. Visual Document / Multimodal RAG** | `MultiModalEncoder` (`jina-embeddings-v4`) | PDF pages, charts, diagrams, and product images |

---

## Pattern 1: One-pass Hybrid Recall + Rerank (Recommended default)

Why this pattern works so well: **one** `encode_hybrid` forward pass produces both dense semantic vectors and sparse lexical weights (capturing exact keywords/IDs), and a dedicated reranker sharpens the final Top-K sent to your LLM.

![Two-Stage Hybrid RAG Pipeline with VJet](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/rag-pipeline.png)

```python
from vjet import CrossEncoderReranker, EmbeddingEngine
from vjet.sparse import sparse_dot

# Ingest once (store dense + sparse in Milvus / Qdrant / local index)
with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    doc_h = eng.encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")
    q_h = eng.encode_hybrid([query], query=True, dense=True, sparse=True, return_tensors="np")

# Stage 1: Reciprocal Rank Fusion (RRF) over dense + sparse top candidates
dense_order = (doc_h["dense"] @ q_h["dense"][0]).argsort()[::-1]
sparse_scores = [sparse_dot(q_h["sparse"][0], sp) for sp in doc_h["sparse"]]
sparse_order = sorted(range(len(docs)), key=lambda i: sparse_scores[i], reverse=True)

rrf: dict[int, float] = {}
for rank, idx in enumerate(dense_order[:50]):
    rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank)
for rank, idx in enumerate(sparse_order[:50]):
    rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank)

top_ids = [idx for idx, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:20]]
candidates = [docs[i] for i in top_ids]

# Stage 2: Cross-encoder rerank to final Top-5 context for your LLM
with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank(query, candidates, top_k=5)

final_context = [docs[top_ids[item["index"]]] for item in ranked]
for pos, item in enumerate(ranked, 1):
    print(f"#{pos} (doc={top_ids[item['index']]}, score={item['score']:.3f}): {docs[top_ids[item['index']]]}")
```

**Input / Output**:
- **Inputs**: `docs` (`list[str]`) and `query` (`str`).
- **Stage-1 output**: `top_ids` (`list[int]`, top-20 fused candidate indices from dense + sparse RRF).
- **Stage-2 output**: `ranked` (`list[{"index": int, "score": float}]` over `candidates`), mapped back via `top_ids[item["index"]]` to produce `final_context` (`list[str]`).

Example output:

```text
#1 (doc=0, score=5.842): Error E-4012: TLS handshake timeout when connecting to the upstream gateway.
#2 (doc=3, score=-1.104): Use vjet serve --api-key to enable constant-time Bearer authentication.
```

## Pattern 2: Single-Model Recall + ColBERT MaxSim (Zero extra reranker VRAM)

If you only have VRAM for one model (`~1.5 GB` for `bge-m3`), skip loading a separate reranker: use dense vectors for fast stage-1 recall, and ColBERT token vectors from the **same** `encode_hybrid` pass for stage-2 MaxSim rescoring:

```python
import torch
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    doc_h = eng.encode_hybrid(docs, dense=True, colbert=True, return_tensors="pt")
    q_h = eng.encode_hybrid([query], query=True, dense=True, colbert=True, return_tensors="pt")

# Stage 1: Fast dense top-30 recall
dense_scores = doc_h["dense"] @ q_h["dense"][0]
top_ids = torch.topk(dense_scores, k=min(30, len(docs))).indices.tolist()

# Stage 2: ColBERT MaxSim rescoring on top-30
rescored = sorted(
    [(maxsim_score(q_h["colbert"][0], doc_h["colbert"][i]), i) for i in top_ids],
    reverse=True,
)
final_context = [docs[i] for _, i in rescored[:5]]
```

## Pattern 3: Plugging VJet HTTP Server into Milvus, Qdrant & OpenAI SDK

For production services, run `vjet serve` once as your shared vector & rerank microservice:

```bash
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 \
  --host 0.0.0.0 --port 8000 --api-key "sk-prod-key"
```

- **OpenAI SDK / LangChain / LlamaIndex**: set `base_url="http://127.0.0.1:8000/v1"` and `api_key="sk-prod-key"` — works with zero code changes for `/v1/embeddings`.
- **Cohere / Jina rerank connectors**: point your RAG framework's Cohere/Jina reranker endpoint at `http://127.0.0.1:8000/v1/rerank`.
- **Milvus / Qdrant ingestion**: call `POST /embed` with `{"sparse_output": true}` (or `EmbeddingClient.encode` + `encode_sparse`) to write both dense and sparse vectors into your hybrid collection, then call `POST /v1/rerank` on retrieved candidates before passing context to your LLM.

## Next steps

- Deep-dive per paradigm: [Dense & Sparse](./embeddings.md) · [ColBERT](./colbert.md) · [Reranking](./reranking.md) · [Multimodal](./multimodal.md)
- Tune latency, memory & batching for production: [Deployment & Tuning](./deployment.md)
