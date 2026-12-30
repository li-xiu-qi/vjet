# Dense & Sparse Embeddings

VJet computes dense semantic vectors and sparse lexical weights through `EmbeddingEngine` (PyTorch) and `OnnxEmbeddingEngine` (zero-PyTorch ONNX Runtime).

## 1. Dense semantic embeddings

Use `EmbeddingEngine` with a `with` block so accelerator memory and patched Triton kernels are released automatically on exit:

```python
from vjet import EmbeddingEngine

docs = [
    "VJet runs packed varlen_attn with fused Triton kernels on CUDA.",
    "ONNX Runtime lets you deploy embeddings on CPU without PyTorch.",
]

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    # Document vectors (no query prefix)
    doc_vecs = eng.encode(docs, return_tensors="np")  # np.ndarray float32 (2, dim)

    # Query vector (applies model query prefix automatically)
    q_vec = eng.encode(
        ["how does vjet speed up cuda?"],
        query=True,
        return_tensors="np",
    )

scores = doc_vecs @ q_vec[0]
print("Shape:", doc_vecs.shape, "dtype:", doc_vecs.dtype)
print("Cosine scores:", [round(float(s), 4) for s in scores])
```

**Input / Output**:
- **Input**: `texts` (`str | Sequence[str]`), `query=True` to prepend the model's query prefix, `return_tensors="np" | "pt" | None` (default `None` returns `list[list[float]]`).
- **Output**: L2-normalized float32 embeddings of shape `(N, dim)`.

Example output:

```text
Shape: (2, 1024) dtype: float32
Cosine scores: [0.8412, 0.3195]
```

### Matryoshka dimension truncation (`output_dimension`)

Models trained with Matryoshka Representation Learning (such as `Qwen3-Embedding` or `jina-embeddings-v4`) let you shrink vector storage on the fly without retraining:

```python
vecs_512 = eng.encode(docs, output_dimension=512, return_tensors="np")  # (2, 512)
```

### Custom task prompts (`prompt`)

Override the model's default query prefix for specialized retrieval tasks:

```python
q_vec = eng.encode(
    ["binary search in rust"],
    prompt="Instruct: Retrieve matching code snippets\nQuery: ",
    return_tensors="np",
)
```

## 2. Sparse lexical weights (exact terms, IDs & codes)

Dense vectors capture meaning but can miss exact identifiers (error codes, SKUs, API names). On models with a sparse linear head such as `BAAI/bge-m3`, `encode_sparse` outputs `{token_id: weight}` lexical maps that you can score directly with `vjet.sparse.sparse_dot`:

```python
from vjet import EmbeddingEngine
from vjet.sparse import sparse_dot

docs = [
    "Error E-4012: TLS handshake timeout on upstream gateway.",
    "How to configure HTTP/1.1 keep-alive in Python.",
]

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    q_sp = eng.encode_sparse(["fix error E-4012"], query=True)[0]
    d_sp = eng.encode_sparse(docs)

for i, sp in enumerate(d_sp):
    print(f"doc {i} lexical score:", round(sparse_dot(q_sp, sp), 4))
```

**Input / Output**:
- **Input**: `texts` (`str | Sequence[str]`), `query` (`bool`).
- **Output**: `list[dict[int, float]]`, one `{token_id: positive_weight}` dict per input text.

Example output:

```text
doc 0 lexical score: 0.4218
doc 1 lexical score: 0.0135
```

## 3. One-pass Dense + Sparse (`encode_hybrid`)

Instead of running the transformer twice, compute dense and sparse outputs together in one forward pass:

```python
out = eng.encode_hybrid(
    docs,
    dense=True,
    sparse=True,
    return_tensors="np",
)
print("Keys:", list(out.keys()))
print("Dense shape:", out["dense"].shape, "Sparse entries:", [len(d) for d in out["sparse"]])
```

**Output (`HybridOutput` dict)**:
- `out["dense"]`: `np.ndarray` of shape `(N, dim)` (or `None` when `dense=False`)
- `out["sparse"]`: `list[dict[int, float]]` of length `N` (or `None` when `sparse=False`)
- `out["colbert"]`: `list[np.ndarray]` of length `N` (or `None` when `colbert=False`)

Example output:

```text
Keys: ['dense', 'sparse', 'colbert']
Dense shape: (2, 1024) Sparse entries: [11, 9]
```

## 4. Drop-in Sentence-Transformers migration (`SentenceEncoder`)

Existing codebases using `sentence-transformers` can switch to `SentenceEncoder` with familiar parameter names:

```python
from vjet import SentenceEncoder

with SentenceEncoder("./bge-m3", device="cpu", local_files_only=True) as model:
    emb = model.encode(["hello", "world"], normalize_embeddings=True, convert_to_numpy=True)
    sim = model.similarity(emb[:1], emb[1:])
```

## 5. Zero-PyTorch CPU embeddings (`OnnxEmbeddingEngine`)

For CPU or edge deployments without PyTorch, export once with `export_onnx_model` and run `OnnxEmbeddingEngine`:

```python
from vjet import OnnxEmbeddingEngine

with OnnxEmbeddingEngine("./bge-small-onnx", device="cpu") as eng:
    vecs = eng.encode(["fast cpu embeddings"], return_tensors="np")
```

Next: combine embeddings with [ColBERT Multi-Vector](./colbert.md), [Reranking](./reranking.md), or end-to-end [Building RAG with VJet](./rag.md).
