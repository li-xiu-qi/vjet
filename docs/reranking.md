# Reranking Inference

Bi-encoder embeddings encode queries and documents separately, which makes retrieval fast over millions of documents. **Rerankers** read the `(query, document)` pair jointly with full cross-attention, dramatically lifting top-K precision on the top 20 to 100 recalled candidates.

VJet supports both major reranker families through a single interface (`CrossEncoderReranker` for PyTorch and `OnnxReranker` for zero-PyTorch CPU/DirectML).

## 1. Sequence-classification rerankers (`bge-reranker-v2-m3`)

Standard cross-encoders output raw regression logits (higher means more relevant; values are unbounded and can be negative or greater than 1). Length sorting is enabled by default (`sort_by_length=True`, **+54.5% throughput** with `0.0` logit diff):

```python
from vjet import CrossEncoderReranker

docs = [
    "VJet supports OpenAI /v1/embeddings, TEI /embed, and Cohere /v1/rerank.",
    "Boil pasta in salted water for 8 to 10 minutes until al dente.",
    "Packed varlen attention eliminates padding waste on variable-length batches.",
]

with CrossEncoderReranker(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    local_files_only=False,
) as rr:
    # Raw scores in original document order
    scores = rr.score("Which HTTP APIs does VJet expose?", docs, batch_size=16)

    # Top-K sorted descending by score
    ranked = rr.rank("Which HTTP APIs does VJet expose?", docs, top_k=2)
    print("Raw scores:", [round(s, 4) for s in scores])
    print("Ranked:", ranked)
```

**Input / Output**:
- **Input**: `query` (`str`), `documents` (`Sequence[str]`), `top_k` (`int | None`), `batch_size` (`int`).
- **Output**: `score()` returns `list[float]` aligned to input order; `rank()` returns `list[{"index": int, "score": float}]` sorted descending by `score` (ties broken by `index`). For sequence classifiers, `score` is an unbounded raw logit.

Example output:

```text
Raw scores: [5.3122, -8.4210, 0.4185]
Ranked: [{'index': 0, 'score': 5.3122}, {'index': 2, 'score': 0.4185}]
```

## 2. Instruction-steered CausalLM rerankers (`Qwen3-Reranker`)

`CrossEncoderReranker` automatically detects `ForCausalLM` Yes/No rerankers (like `Qwen/Qwen3-Reranker-0.6B`), applies their official `chat_template`, left padding, and left truncation, and returns calibrated `[0, 1]` `P(yes)` probabilities.

You can pass a custom `instruction` to steer relevance rules per domain:

```python
from vjet import CrossEncoderReranker

with CrossEncoderReranker(
    "Qwen/Qwen3-Reranker-0.6B",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank(
        "Which HTTP APIs does VJet expose?",
        docs,
        top_k=2,
        instruction="Retrieve technical documentation that directly lists supported endpoints",
    )
    print("Ranked (P(yes)):", ranked)
```

**Output**: `score` is a calibrated `P(yes)` probability in `[0.0, 1.0]`.

Example output:

```text
Ranked (P(yes)): [{'index': 0, 'score': 0.9941}, {'index': 2, 'score': 0.1428}]
```

## 3. Zero-PyTorch CPU reranking (`OnnxReranker`)

Export a sequence-classification reranker once with `export_onnx_model(..., task="text-classification")`, then run `OnnxReranker` with only `.[onnx]`:

```python
from vjet import OnnxReranker

with OnnxReranker("./bge-reranker-onnx", device="cpu") as rr:
    ranked = rr.rank("what is vjet", docs, top_k=2)
```

## 4. CLI & HTTP reranking (`/rerank` & `/v1/rerank`)

Run standalone reranking from the CLI:

```bash
vjet rerank --model ./bge-reranker-v2-m3 --query "what is vjet" \
  --doc "VJet is a vector inference engine" --doc "pasta recipe" \
  --top-k 1 --device cpu --local-files-only
```

Example CLI JSON output:

```json
{
  "model": "./bge-reranker-v2-m3",
  "query": "what is vjet",
  "backend": "torch",
  "data": [{"index": 0, "score": 5.3122}]
}
```

Or mount a reranker alongside your embedding model in `vjet serve`:

```bash
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 --port 8000
```

`vjet serve` exposes both **TEI `POST /rerank`** and **Cohere / Jina `POST /v1/rerank`**, and you can call it via `EmbeddingClient.rerank(query, documents, top_k=..., return_text=True)`. See [HTTP API Guide](./http-api.md#rerank-rerank-vs-v1rerank) for exact request/response schemas.
