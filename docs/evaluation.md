# Evaluating Retrieval Systems: Recall@K, MRR & NDCG

Changing chunk size, switching from `bge-m3` to `Qwen3-Embedding`, truncating to 512 dims, or adding a reranker should never be decided by eyeballing two queries.

With just **30–100 real `(query, relevant_doc_ids)` pairs** from your domain, you can benchmark every retrieval change in seconds using three standard metrics.

## 1. The three metrics that matter

| Metric | What it measures | When to prioritize it |
|---|---|---|
| **Recall@K** | Fraction of relevant docs found anywhere in Top-K | **Stage-1 recall** (if the right doc is not in Top-20, the reranker and LLM can never see it) |
| **MRR@K** (Mean Reciprocal Rank) | How high the **first** relevant doc ranks (`1/1`, `1/2`, `1/3`...) | Single-answer FAQ, error-code lookup, doc search |
| **NDCG@K** | Ranking quality across **multiple** relevant docs with position discount | Multi-doc RAG where several chunks contribute to the final answer |

## 2. Complete VJet offline evaluation harness (Dense vs. Hybrid vs. Rerank)

Save and run this self-contained script to measure **Dense-only**, **Dense + Sparse RRF**, and **Hybrid + CrossEncoderReranker** side-by-side on the exact same dataset:

```python
import math
import numpy as np
from vjet import CrossEncoderReranker, EmbeddingEngine
from vjet.sparse import sparse_dot

corpus = [
    "Error E-4012: TLS handshake timeout when connecting to the upstream gateway.",
    "VJet packed varlen_attn eliminates padding compute on CUDA GPUs.",
    "Use output_dimension=512 with Qwen3-Embedding to halve vector RAM.",
    "Start the HTTP service with vjet serve --api-key for Bearer auth.",
    "Export ONNX with quantize_int8=True for zero-PyTorch CPU deployment.",
]

# Ground-truth evaluation set: (query, set_of_relevant_doc_indices)
eval_set = [
    ("How do I troubleshoot E-4012 TLS timeout?", {0}),
    ("How to cut vector database memory in half?", {2}),
    ("Run VJet on CPU without installing PyTorch", {4}),
    ("Protect /v1/embeddings with an API key", {3}),
]

def evaluate_rankings(rankings: list[list[int]], gold: list[set[int]], k: int = 3) -> dict[str, float]:
    recalls, mrrs, ndcgs = [], [], []
    for pred, rel in zip(rankings, gold):
        top = pred[:k]
        hits = [1 if idx in rel else 0 for idx in top]
        recalls.append(sum(hits) / len(rel))
        mrrs.append(next((1.0 / (r + 1) for r, h in enumerate(hits) if h), 0.0))
        dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(rel), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"MRR@{k}": round(float(np.mean(mrrs)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
    }

queries = [q for q, _ in eval_set]
gold = [rel for _, rel in eval_set]

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    d_h = eng.encode_hybrid(corpus, dense=True, sparse=True, return_tensors="np")
    q_h = eng.encode_hybrid(queries, query=True, dense=True, sparse=True, return_tensors="np")

# Strategy A: Dense only
dense_rankings = [
    (d_h["dense"] @ q_h["dense"][qi]).argsort()[::-1].tolist()
    for qi in range(len(queries))
]

# Strategy B: Dense + Sparse RRF
hybrid_rankings = []
for qi in range(len(queries)):
    d_ord = dense_rankings[qi]
    sp_scores = [sparse_dot(q_h["sparse"][qi], sp) for sp in d_h["sparse"]]
    s_ord = sorted(range(len(corpus)), key=lambda i: sp_scores[i], reverse=True)
    rrf: dict[int, float] = {}
    for r, idx in enumerate(d_ord):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + r)
    for r, idx in enumerate(s_ord):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + r)
    hybrid_rankings.append([idx for idx, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)])

# Strategy C: Hybrid Top-5 + CrossEncoderReranker
rerank_rankings = []
with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    for qi, q in enumerate(queries):
        cand_ids = hybrid_rankings[qi][:5]
        ranked = rr.rank(q, [corpus[i] for i in cand_ids])
        rerank_rankings.append([cand_ids[item["index"]] for item in ranked])

for name, rk in [
    ("Dense only", dense_rankings),
    ("Dense + Sparse RRF", hybrid_rankings),
    ("Hybrid + Reranker", rerank_rankings),
]:
    print(f"{name:20s} ->", evaluate_rankings(rk, gold, k=3))
```

**Input / Output**:
- **Input**: `corpus` (`list[str]`) and `eval_set` (`list[(query, set[int])]`).
- **Output**: dictionary with `Recall@3`, `MRR@3`, and `NDCG@3` in `[0.0, 1.0]` for each retrieval pipeline.

Example output:

```text
Dense only           -> {'Recall@3': 0.75, 'MRR@3': 0.625, 'NDCG@3': 0.6577}
Dense + Sparse RRF   -> {'Recall@3': 1.0, 'MRR@3': 0.875, 'NDCG@3': 0.9077}
Hybrid + Reranker    -> {'Recall@3': 1.0, 'MRR@3': 1.0, 'NDCG@3': 1.0}
```

## 3. How to build a realistic evaluation set in 30 minutes

- **Start from real user queries**: export 50–100 failed or high-frequency queries from your search logs or support tickets instead of inventing clean textbook questions.
- **Include hard negatives**: queries with error codes, abbreviations, negations (*"without PyTorch"*), and mixed CN/EN terms expose gaps between dense-only and hybrid+rerank immediately.
- **Re-run on every pipeline change**: keep this script in CI or run it locally whenever you change chunking, model weights, `output_dimension`, or reranker settings.

Next: apply these metrics to full systems in [Building RAG with VJet](./rag.md) and [Hands-On Tutorials](./tutorials.md).
