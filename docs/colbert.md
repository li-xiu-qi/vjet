# ColBERT Multi-Vector Inference

Single-vector embeddings compress an entire paragraph into one vector. **ColBERT late interaction** keeps one compact vector per token and scores query-document pairs via **MaxSim** (for each query token, take its maximum similarity across all document tokens, then sum). This preserves fine-grained term and phrase matching at a fraction of cross-encoder cost.

![ColBERT Late Interaction and MaxSim Scoring](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/colbert-maxsim.png)

## 1. Encoding token multi-vectors (`encode_colbert`)

On models with a ColBERT projection head (such as `BAAI/bge-m3` with `colbert_linear.pt`), call `encode_colbert` and score with `vjet.colbert.maxsim_score` or `maxsim_scores`:

```python
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score, maxsim_scores

docs = [
    "VJet runs padding-free packed varlen_attn with fused Triton kernels on CUDA.",
    "Sourdough fermentation depends on temperature, hydration, and flour protein.",
]
queries = ["How does VJet accelerate CUDA attention?"]

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    q_vecs = eng.encode_colbert(queries, query=True, return_tensors="pt")
    d_vecs = eng.encode_colbert(docs, return_tensors="pt")

# Single pair score
print("Query token shape:", tuple(q_vecs[0].shape), "Doc 0 shape:", tuple(d_vecs[0].shape))
print("Pair 0 MaxSim:", round(maxsim_score(q_vecs[0], d_vecs[0]), 4))

# Full query x doc score matrix
matrix = maxsim_scores(q_vecs, d_vecs)
print("Score matrix:", [[round(x, 4) for x in row] for row in matrix])
```

**Input / Output**:
- **Input**: `texts` (`str | Sequence[str]`), `query` (`bool`), `return_tensors="pt" | "np" | None`.
- **Output**: `encode_colbert` returns `list[Tensor]` (or `list[np.ndarray]`), one 2D matrix of shape `(num_tokens_i, dim)` per text. `maxsim_score(q, d)` returns a `float`; `maxsim_scores(qs, ds)` returns a `len(qs) x len(ds)` nested `list[list[float]]`.

Example output:

```text
Query token shape: (11, 1024) Doc 0 shape: (18, 1024)
Pair 0 MaxSim: 0.7842
Score matrix: [[0.7842, 0.2914]]
```

Use `return_tensors="pt"` when passing outputs directly into `maxsim_score` / `maxsim_scores`, or `return_tensors="np"` when storing multi-vectors in a vector database (such as Qdrant or Milvus).

## 2. One-pass 3-way hybrid (`dense + sparse + colbert`)

When your pipeline needs both fast single-vector recall and ColBERT fine-grained scoring, `encode_hybrid` shares a single backbone pass across all three heads:

```python
with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    h = eng.encode_hybrid(
        docs,
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="np",
    )
# h["dense"]:   np.ndarray (N, 1024)
# h["sparse"]:  list[dict[int, float]]
# h["colbert"]: list[np.ndarray] of shape (tokens_i, 1024)
```

On NVIDIA GB10, `encode_hybrid(..., return_tensors="np")` runs at **365.5 texts/s** (`2.22x` faster than returning Python lists) while producing all three representations at once.

## 3. Serving ColBERT over HTTP & CLI

Enable the ColBERT head on `vjet serve` with `--colbert`:

```bash
vjet serve --model ./bge-m3 --colbert --port 8000 --local-files-only
```

Then request token vectors via `EmbeddingClient.encode_colbert` or `POST /embed` with `{"colbert": true}`:

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000") as client:
    multi_vecs = client.encode_colbert(["hello world"], query=True)
```

Or directly from the terminal:

```bash
vjet encode --model ./bge-m3 --colbert --text "hello world" --device cpu --local-files-only
```

Example CLI JSON output (vectors truncated for readability):

```json
{
  "model": "./bge-m3",
  "backend": "torch",
  "query": false,
  "sparse": false,
  "colbert": true,
  "data": [[[0.012, -0.041, "..."], [0.031, 0.019, "..."]]]
}
```

Next: see how to pair dense recall with ColBERT MaxSim reranking in [Building RAG with VJet](./rag.md).
