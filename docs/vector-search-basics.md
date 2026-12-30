# Vector Search & Semantic Retrieval Fundamentals

Traditional search engines (BM25 / SQL `LIKE`) match **exact words**. When a user searches for *"TLS handshake timeout"* but your runbook says *"gateway connection timed out during SSL setup"*, pure keyword search misses the document completely.

**Vector search** solves this by mapping text (or images) into dense numeric vectors where semantically similar meanings land close together, regardless of wording.

![Keyword Search vs. Vector Semantic Search](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/vector-space-basics.png)

## 1. Embeddings, cosine similarity, and L2 normalization

An embedding model turns any sentence into a fixed-length vector (for example, `1024` float32 numbers). Similarity between a query vector $q$ and a document vector $d$ is measured by **cosine similarity**:

$$\cos(q, d) = \frac{q \cdot d}{\|q\| \|d\|}$$

VJet returns **L2-normalized** vectors by default ($\|q\| = \|d\| = 1$), so cosine similarity simplifies to a fast matrix multiplication (`doc_vecs @ q_vec`).

## 2. Your first semantic search in 20 lines of VJet

Run this script on either GPU (`device="cuda"`) or CPU (`device="cpu"`, `dtype="float32"`):

```python
import numpy as np
from vjet import EmbeddingEngine

docs = [
    "Gateway connection timed out during SSL setup.",
    "TLS certificate renewal guide for internal load balancers.",
    "PostgreSQL vacuum tuning for write-heavy workloads.",
]
query = "TLS handshake timeout"

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    doc_vecs = eng.encode(docs, return_tensors="np")
    q_vec = eng.encode([query], query=True, return_tensors="np")[0]

scores = doc_vecs @ q_vec
for idx in np.argsort(scores)[::-1]:
    print(f"doc={idx} cos={scores[idx]:.4f} | {docs[idx]}")
```

**Input / Output**:
- **Input**: `docs` (`list[str]`) encoded as passages (`query=False`, default); `query` encoded with `query=True` so VJet attaches the model's asymmetric retrieval prefix.
- **Output**: L2-normalized `np.ndarray` (`float32`), shapes `(3, 1024)` and `(1024,)`; `doc_vecs @ q_vec` yields cosine scores in `[-1, 1]`.

Example output:

```text
doc=0 cos=0.8416 | Gateway connection timed out during SSL setup.
doc=1 cos=0.4128 | TLS certificate renewal guide for internal load balancers.
doc=2 cos=0.1492 | PostgreSQL vacuum tuning for write-heavy workloads.
```

Even though doc 1 shares the literal token `"TLS"` and doc 0 does not, semantic search ranks doc 0 first by a wide margin.

## 3. Why `query=True` matters (asymmetric retrieval)

Queries are short questions (*"TLS handshake timeout"*); documents are longer answers or runbooks. Modern retrieval models (`Qwen3-Embedding`, `bge-*`, `e5-*`) are trained with an explicit query instruction prefix.

- Pass `query=True` when encoding user queries so VJet prepends the model's default query prefix automatically.
- Keep `query=False` (the default) when indexing documents.
- To steer retrieval toward a specialized domain (code, legal, support), pass a custom `prompt="..."`.

## 4. When dense search alone is not enough

Dense vectors excel at paraphrases, synonyms, and cross-lingual matching, but they can blur exact identifiers (error codes like `E-4012`, SKUs, API flags) or multi-hop relevance. That is why production retrieval stacks combine paradigms:

| Need | Add this paradigm in VJet |
|---|---|
| Exact codes, SKUs, and acronyms | [Dense + Sparse Hybrid (`encode_hybrid`)](./embeddings.md) |
| Fine-grained token matching without a 2nd model | [ColBERT Late Interaction (`encode_colbert`)](./colbert.md) |
| Maximum Top-K precision for RAG | [Cross-Encoder & Qwen3 Reranking](./reranking.md) |
| PDFs, screenshots, and photos | [Multimodal Retrieval (`MultiModalEncoder`)](./multimodal.md) |

Next chapter: [Text Chunking & Preprocessing](./chunking.md).
