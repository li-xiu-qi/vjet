# Hands-On Tutorials

Six end-to-end walkthroughs designed to take you from a fresh terminal to a working system, with explicit input/output contracts and a check at every step.

## Vector Search Curriculum Map

New to vector search? Follow the 9-chapter course in order, or jump straight to the hands-on walkthroughs below:

| Module | Chapters |
|---|---|
| **1. Fundamentals** | [Vector Search Basics](./vector-search-basics.md) · [Text Chunking](./chunking.md) |
| **2. Core Paradigms** | [Dense & Sparse](./embeddings.md) · [ColBERT Multi-Vector](./colbert.md) · [Reranking](./reranking.md) · [Multimodal](./multimodal.md) |
| **3. Compression & Eval** | [Matryoshka & Quantization](./compression.md) · [Recall@K / MRR / NDCG Evaluation](./evaluation.md) |
| **4. Production RAG** | [Building RAG with VJet](./rag.md) · [HTTP API](./http-api.md) · [Deployment & Tuning](./deployment.md) |

## Tutorial 1: Build a two-stage hybrid search & rerank pipeline in 10 minutes

**What you will build**: a self-contained Python script that indexes documents with one-pass dense + sparse vectors (`BAAI/bge-m3`), fuses both scores to recall top candidates, and reranks them with `BAAI/bge-reranker-v2-m3`.

**Prerequisites**: Python 3.10+, `pip install -e ".[torch]"`, and either a CUDA GPU (`device="cuda"`) or CPU (`device="cpu"`).

### Step 1: Verify your installation

```bash
python -c "import vjet; print(vjet.__version__)"
```

**Success check**: prints `0.1.0` immediately (under 0.1s, since `import vjet` is lazy).

### Step 2: Run one-pass hybrid indexing + two-stage reranking

Save the following as `hybrid_search_demo.py` (swap `device="cuda"` to `"cpu"` and `dtype="float16"` to `"float32"` on CPU-only machines):

```python
import numpy as np
from vjet import CrossEncoderReranker, EmbeddingEngine
from vjet.sparse import sparse_dot

corpus = [
    "Error E-4012: TLS handshake timeout when connecting to the upstream gateway.",
    "VJet accelerates embeddings on CUDA using packed varlen_attn and Triton.",
    "How to tune PostgreSQL shared_buffers and work_mem for analytical queries.",
    "Use vjet serve --api-key to enable constant-time Bearer authentication.",
]
query = "How do I fix error E-4012 TLS timeout?"

# 1. Encode corpus and query in one forward pass (dense + sparse)
with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    doc_h = eng.encode_hybrid(
        corpus, dense=True, sparse=True, return_tensors="np"
    )
    q_h = eng.encode_hybrid(
        [query], query=True, dense=True, sparse=True, return_tensors="np"
    )

# 2. Fuse dense cosine + sparse lexical scores for stage-1 recall
dense_scores = doc_h["dense"] @ q_h["dense"][0]
fused = []
for i in range(len(corpus)):
    lex = sparse_dot(q_h["sparse"][0], doc_h["sparse"][i])
    fused.append((0.6 * float(dense_scores[i]) + 0.4 * lex, i))
fused.sort(reverse=True)
top_indices = [idx for _, idx in fused[:3]]
candidates = [corpus[i] for i in top_indices]
print("Stage-1 recall indices:", top_indices)

# 3. Rerank stage-1 candidates with CrossEncoderReranker
with CrossEncoderReranker(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank(query, candidates, top_k=2)

for rank_pos, item in enumerate(ranked, 1):
    orig_idx = top_indices[item["index"]]
    print(f"#{rank_pos} (score={item['score']:.3f}): {corpus[orig_idx]}")
```

Run it:

```bash
python hybrid_search_demo.py
```

**Success check**:
- `Stage-1 recall indices` puts index `0` (`Error E-4012...`) first because sparse lexical matching locks onto the exact error code `E-4012` while dense captures `TLS timeout`.
- `#1` after reranking is the `Error E-4012` document with a strongly positive logit score, cleanly separated from unrelated entries.

---

## Tutorial 2: Benchmark on your own hardware and serve OpenAI-compatible APIs

**What you will build**: a verified local benchmark report on your GPU/CPU followed by a live OpenAI-compatible embedding and reranking server called by the official OpenAI Python SDK.

### Step 1: Benchmark VJet directly on your machine

```bash
vjet bench --model BAAI/bge-m3 --num-texts 128 --batch-size 32 --compare-padded
```

(On CPU-only machines, add `--device cpu`. If weights are already local, pass a local path and `--local-files-only`.)

**Success check**: prints a JSON summary containing `load_ms`, `texts_per_sec`, `peak_vram_mb` (on CUDA), `packed_vs_padded_speedup`, and `min_cos_vs_padded` (expected `> 0.9999` on fp16 CUDA):

```json
{
  "model": "BAAI/bge-m3",
  "backend": "torch",
  "device": "cuda",
  "num_texts": 128,
  "batch_size": 32,
  "max_length": 512,
  "dim": 1024,
  "load_ms": 7640.2,
  "median_ms": 121.4,
  "texts_per_sec": 1054.37,
  "peak_vram_mb": 1342.0,
  "padded_median_ms": 182.6,
  "packed_vs_padded_speedup": 1.504,
  "min_cos_vs_padded": 0.9999612
}
```

### Step 2: Start the HTTP server in Terminal 1

```bash
pip install -e ".[torch,http]"
vjet serve --model BAAI/bge-m3 --rerank-model BAAI/bge-reranker-v2-m3 \
  --host 127.0.0.1 --port 8000 --api-key "sk-local-demo" --access-log
```

### Step 3: Verify health and call via OpenAI SDK in Terminal 2

```bash
curl -s http://127.0.0.1:8000/health
```

**Success check**: returns `{"status": "ok"}`.

Now call `/v1/embeddings` with the official OpenAI SDK and `/rerank` with VJet's zero-dependency `EmbeddingClient`:

```python
from openai import OpenAI
from vjet import EmbeddingClient

oai = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-local-demo")
resp = oai.embeddings.create(model="bge-m3", input=["hello vjet", "vector search"])
print("OpenAI SDK dims:", len(resp.data[0].embedding), "tokens:", resp.usage.total_tokens)

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-local-demo") as cli:
    top = cli.rerank(
        "vector search engine",
        ["VJet computes embeddings fast", "pasta recipe"],
        top_k=1,
        return_text=True,
    )
    print("Top rerank:", top[0])
```

**Success check**: `OpenAI SDK dims` prints `1024`, `tokens` is a positive integer, and `Top rerank` returns index `0` with `"text": "VJet computes embeddings fast"`.

---

## Tutorial 3: Deploy a zero-PyTorch CPU service with ONNX

**What you will build**: a self-contained ONNX model directory exported once, then served on a lightweight CPU machine with **no `torch` or `transformers` installed**.

### Step 1: Export once in a machine with `.[export]`

```bash
pip install -e ".[export]"
python -c "from vjet import export_onnx_model; print(export_onnx_model('BAAI/bge-small-zh-v1.5', './bge-small-onnx', local_files_only=False))"
```

**Success check**: `./bge-small-onnx/` contains `config.json`, `tokenizer.json`, and `model.onnx` (plus `model.onnx.data` if the model exceeds 2 GB). Pass `quantize_int8=True` if you want a 4x smaller INT8 variant (`model_int8.onnx`) for maximum CPU speed.

### Step 2: Benchmark and serve on a pure `.[onnx]` CPU environment

Copy `./bge-small-onnx` to your target CPU host, install only the lightweight runtime, and verify:

```bash
pip install -e ".[onnx,http]"
vjet bench --model ./bge-small-onnx --backend onnx --device cpu --num-texts 128 --local-files-only
```

**Success check**: JSON output reports `"backend": "onnx"`, `"dim": 512`, and `texts_per_sec` without importing PyTorch.

Start the zero-PyTorch HTTP server:

```bash
vjet serve --model ./bge-small-onnx --backend onnx --device cpu --port 8000 --local-files-only
```

Check `GET http://127.0.0.1:8000/info` to confirm `"backend": "onnx"` is live.

---

## Tutorial 4: High-throughput semantic deduplication with Matryoshka vectors

**What you will build**: a batch deduplication script that embeds customer tickets or crawled passages with `Qwen3-Embedding-0.6B` truncated to `512` dims (`output_dimension=512`), cuts vector memory in half, and flags near-duplicate pairs above a cosine threshold.

```python
import numpy as np
from vjet import EmbeddingEngine

tickets = [
    "My card payment failed with error 502 during checkout.",
    "Checkout failed with HTTP 502 when paying by credit card.",
    "How do I export my monthly invoice as a PDF?",
    "Where can I download my monthly billing PDF?",
]

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    vecs = eng.encode(
        tickets,
        batch_size=64,
        output_dimension=512,
        return_tensors="np",
    )

sim = vecs @ vecs.T
threshold = 0.82
dups = [
    (i, j, round(float(sim[i, j]), 4))
    for i in range(len(tickets))
    for j in range(i + 1, len(tickets))
    if sim[i, j] >= threshold
]
print("Embeddings shape:", vecs.shape)
print("Near-duplicate pairs:", dups)
```

**Success check**: `vecs.shape` is `(4, 512)` and `Near-duplicate pairs` groups `(0, 1)` (payment 502) and `(2, 3)` (PDF invoice):

```text
Embeddings shape: (4, 512)
Near-duplicate pairs: [(0, 1, 0.9142), (2, 3, 0.8765)]
```

---

## Tutorial 5: Connect VJet to Qdrant for production hybrid search

**What you will build**: an end-to-end Qdrant hybrid collection populated with VJet's one-pass dense + sparse vectors (`BAAI/bge-m3`), queried with Reciprocal Rank Fusion (RRF), and refined by `CrossEncoderReranker`.

Install the Qdrant client (`pip install qdrant-client`), then run:

```python
from qdrant_client import QdrantClient, models
from vjet import CrossEncoderReranker, EmbeddingEngine

docs = [
    "Error E-4012: TLS handshake timeout on upstream gateway.",
    "VJet packed varlen_attn eliminates padding compute on CUDA.",
    "Use output_dimension=512 to halve vector database RAM.",
]
query = "E-4012 TLS handshake timeout"

# 1. One-pass dense + sparse encoding
with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    doc_h = eng.encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")
    q_h = eng.encode_hybrid([query], query=True, dense=True, sparse=True, return_tensors="np")

# 2. Index into in-memory Qdrant (swap ":memory:" for url="http://localhost:6333" in prod)
client = QdrantClient(":memory:")
client.create_collection(
    collection_name="vjet_docs",
    vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
    sparse_vectors_config={"sparse": models.SparseVectorParams()},
)
client.upsert(
    collection_name="vjet_docs",
    points=[
        models.PointStruct(
            id=i,
            vector={
                "dense": doc_h["dense"][i].tolist(),
                "sparse": models.SparseVector(
                    indices=list(doc_h["sparse"][i].keys()),
                    values=list(doc_h["sparse"][i].values()),
                ),
            },
            payload={"text": docs[i]},
        )
        for i in range(len(docs))
    ],
)

# 3. Hybrid RRF recall in Qdrant + CrossEncoderReranker top-1
hits = client.query_points(
    collection_name="vjet_docs",
    prefetch=[
        models.Prefetch(query=q_h["dense"][0].tolist(), using="dense", limit=10),
        models.Prefetch(
            query=models.SparseVector(
                indices=list(q_h["sparse"][0].keys()),
                values=list(q_h["sparse"][0].values()),
            ),
            using="sparse",
            limit=10,
        ),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=3,
).points

candidates = [p.payload["text"] for p in hits]
with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    top = rr.rank(query, candidates, top_k=1)
print("Final answer context:", candidates[top[0]["index"]], "score:", round(top[0]["score"], 3))
```

**Success check**: prints `Final answer context: Error E-4012: TLS handshake timeout on upstream gateway.` with a strongly positive reranker score.

---

## Tutorial 6: Build a cross-modal photo & PDF search script

**What you will build**: a single script powered by `MultiModalEncoder` (`jina-embeddings-v4`) that indexes local photos or rendered PDF pages and supports **text-to-image**, **image-to-text**, and **image-to-image** search in one vector space.

```python
import numpy as np
from PIL import Image
from vjet import MultiModalEncoder

gallery_paths = ["scene-alpine-lake.jpg", "scene-ocean-sunset.jpg"]
gallery = [Image.open(p).convert("RGB") for p in gallery_paths]
query_photo = Image.open("scene-alpine-query.jpg").convert("RGB")

with MultiModalEncoder(
    "jinaai/jina-embeddings-v4",
    device="cuda",
    dtype="bfloat16",
    task="retrieval",
) as mm:
    gallery_vecs = np.asarray(mm.encode_images(gallery, truncate_dim=512))
    text_q = np.asarray(mm.encode_text(["golden tropical sunset with palm trees"], truncate_dim=512))[0]
    img_q = np.asarray(mm.encode_images([query_photo], truncate_dim=512))[0]

t2i = gallery_vecs @ text_q
i2i = gallery_vecs @ img_q
print("Text-to-Image top match:", gallery_paths[int(np.argmax(t2i))], np.round(t2i, 4).tolist())
print("Image-to-Image top match:", gallery_paths[int(np.argmax(i2i))], np.round(i2i, 4).tolist())
```

**Success check**: text query matches `scene-ocean-sunset.jpg`, while the alpine query photo matches `scene-alpine-lake.jpg`:

```text
Text-to-Image top match: scene-ocean-sunset.jpg [0.1185, 0.7241]
Image-to-Image top match: scene-alpine-lake.jpg [0.8436, 0.1672]
```

See visual previews and PDF document page examples in [Multimodal Inference](./multimodal.md).
