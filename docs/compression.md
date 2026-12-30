# Vector Compression: Matryoshka Truncation & Quantization Funnel

At 10,000 chunks, raw `1024-d float32` vectors take only `40 MB`. At **10 million chunks**, the same vectors consume **40 GB of RAM** before HNSW graph overhead even starts.

Modern embedding engines solve this with two orthogonal levers: **fewer dimensions** (Matryoshka Representation Learning) and **fewer bits per dimension** (FP16 / INT8 / 1-bit binary), combined in a **coarse-to-fine retrieval funnel**.

![Matryoshka Truncation and Coarse-to-Fine Retrieval](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/matryoshka-funnel.png)

## 1. Storage math for 10 million vectors

| Representation | Bytes / vector | RAM for 10M vectors | Compression ratio |
|---|---:|---:|---:|
| `1024-d float32` (baseline) | 4,096 B | 40.0 GB | 1x |
| `512-d float32` (Matryoshka) | 2,048 B | 20.0 GB | 2x |
| `512-d float16` | 1,024 B | 10.0 GB | 4x |
| `256-d int8` (scalar quantized) | 256 B | 2.5 GB | 16x |
| `1024-d 1-bit binary` | 128 B | 1.25 GB | 32x |

## 2. Matryoshka truncation directly in VJet (`output_dimension`)

Models trained with Matryoshka Representation Learning (such as `Qwen/Qwen3-Embedding-0.6B` and `jinaai/jina-embeddings-v4`) pack the most important semantic signal into the **leading dimensions**.

VJet slices and **re-normalizes** automatically when you pass `output_dimension` (or `truncate_dim` on `MultiModalEncoder`):

```python
import numpy as np
from vjet import EmbeddingEngine

docs = [
    "VJet supports Matryoshka dimension truncation via output_dimension.",
    "Reduce vector database RAM by storing 512-d or 256-d embeddings.",
    "How to brew pour-over coffee at 92 degrees Celsius.",
]
query = "How do I reduce vector memory usage?"

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    for dim in (1024, 512, 256):
        d_vecs = eng.encode(docs, output_dimension=dim, return_tensors="np")
        q_vec = eng.encode([query], query=True, output_dimension=dim, return_tensors="np")[0]
        scores = np.round(d_vecs @ q_vec, 4).tolist()
        kb = d_vecs.nbytes / 1024
        print(f"dim={dim:4d} | bytes={kb:.2f} KB | scores={scores}")
```

**Input / Output**:
- **Input**: `output_dimension` (`int | None`) on `EmbeddingEngine.encode()`; `truncate_dim` on `MultiModalEncoder.encode_text()` / `encode_images()`.
- **Output**: L2-normalized `np.ndarray` (`float32`) of shape `(N, output_dimension)`.

Example output:

```text
dim=1024 | bytes=12.00 KB | scores=[0.6842, 0.8519, 0.1124]
dim= 512 | bytes= 6.00 KB | scores=[0.6791, 0.8463, 0.1180]
dim= 256 | bytes= 3.00 KB | scores=[0.6685, 0.8340, 0.1294]
```

## 3. Coarse-to-fine funnel: compact recall + full-precision rescore

When scaling to millions of documents, you do not have to accept the recall loss of aggressive compression:

1. **Stage 1 (RAM / fast scan)**: store compact `256-d` or `INT8` / `1-bit` vectors in memory and retrieve the **Top-100** candidates in milliseconds.
2. **Stage 2 (disk / full precision or reranker)**: rescore only those 100 candidates with full `1024-d fp16` vectors from disk (mmap) or pass the top 20 directly to `CrossEncoderReranker`.

Here is a minimal NumPy scalar INT8 quantization + full-precision rescore example on top of VJet outputs:

```python
import numpy as np

# Suppose doc_vecs_fp32 (N, 512) and q_vec (512,) come from VJet
# 1. Symmetric per-vector INT8 quantization (4x smaller than fp32)
scales = np.max(np.abs(doc_vecs_fp32), axis=1, keepdims=True) / 127.0
doc_vecs_int8 = np.clip(np.round(doc_vecs_fp32 / np.maximum(scales, 1e-8)), -127, 127).astype(np.int8)

# 2. Fast Stage-1 INT8 recall (Top-50)
approx_scores = (doc_vecs_int8.astype(np.float32) * scales) @ q_vec
top_50 = np.argsort(approx_scores)[::-1][:50]

# 3. Exact Stage-2 rescore on Top-50 only
exact_scores = doc_vecs_fp32[top_50] @ q_vec
top_5 = top_50[np.argsort(exact_scores)[::-1][:5]]
```

## 4. Rule of thumb before compressing

- Always verify whether your model was trained with Matryoshka loss (`Qwen3-Embedding`, `jina-embeddings-v4`, `nomic-embed` support it natively; older models lose accuracy fast when truncated).
- Measure **Recall@10** on your own domain queries before and after compression (see next chapter).

Next chapter: [Evaluating Retrieval Systems: Recall@K, MRR & NDCG](./evaluation.md).
