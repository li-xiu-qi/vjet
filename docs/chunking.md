# Text Chunking & Preprocessing for Vector Indexing

Most retrieval failures happen **before** the vector database is even queried. Feed a 10-page document into an embedding model as one string and two things go wrong:

1. **Hard truncation**: anything past `max_length` (typically `512` to `8192` tokens) is silently dropped.
2. **Semantic dilution**: averaging 20 unrelated paragraphs into a single vector smears every topic so no specific question matches strongly.

Good chunking splits documents into focused, self-contained units while preserving structural context.

## 1. Choosing a chunking strategy

| Strategy | Chunk size | Overlap | Best for |
|---|---|---|---|
| **Structure-aware (Markdown / HTML headings)** | 250–600 tokens | 0–50 tokens | Technical docs, wikis, API manuals (recommended default) |
| **Recursive paragraph / sentence split** | 300–512 tokens | 50–80 tokens | Plain prose, articles, support transcripts |
| **Parent-child (small-to-big)** | Index 150–250 tokens, return 800-token parent | 30 tokens | High-precision RAG where the LLM needs broader surrounding context |

## 2. Structure-aware chunking + title injection with VJet

A common mistake is dropping section titles when splitting paragraphs. Prepending the document title and heading breadcrumb (`# Doc > ## Section`) to each chunk prevents orphan pronouns (*"this flag"*, *"it"*) from losing their subject:

```python
import re
from dataclasses import dataclass
from vjet import EmbeddingEngine

@dataclass
class Chunk:
    doc_id: str
    heading: str
    text: str

def chunk_markdown(doc_id: str, markdown: str, max_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    sections = re.split(r"(?m)^(?=#{1,3}\s)", markdown.strip())
    chunks: list[Chunk] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].lstrip("#").strip() if lines[0].startswith("#") else doc_id
        body = "\n".join(lines[1:]).strip() if lines[0].startswith("#") else sec
        start = 0
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunks.append(Chunk(doc_id=doc_id, heading=heading, text=f"{heading}\n\n{piece}"))
            if start + max_chars >= len(body):
                break
            start += max_chars - overlap
    return chunks

sample_md = """
# VJet Serving Guide

## Authentication
Pass --api-key to vjet serve to require Bearer authentication on /v1/embeddings and /v1/rerank.

## Batching & Memory
Use --max-batch-tokens to cap activation VRAM on long-context batches without shrinking batch_size globally.
"""

chunks = chunk_markdown("serving-guide", sample_md, max_chars=240, overlap=40)
with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    vecs = eng.encode([c.text for c in chunks], batch_size=32, max_length=512, return_tensors="np")

print("Chunks created:", len(chunks), "Vectors shape:", vecs.shape)
for i, c in enumerate(chunks):
    print(f"[{i}] heading={c.heading!r} chars={len(c.text)}")
```

**Input / Output**:
- **Input**: raw Markdown string, `max_chars` (target chunk window), and `overlap` (sliding overlap for long sections).
- **Output**: `list[Chunk]` with heading metadata preserved, plus L2-normalized `np.ndarray` of shape `(len(chunks), dim)`.

Example output:

```text
Chunks created: 2 Vectors shape: (2, 1024)
[0] heading='Authentication' chars=110
[1] heading='Batching & Memory' chars=126
```

## 3. Why variable-length chunks stay fast on VJet

Real chunks vary widely in length (a short table header might be 40 tokens while a dense paragraph is 480 tokens). Standard padded inference pads every chunk in a batch up to 480 tokens, wasting GPU compute on zeros.

VJet's packed `varlen_attn` path concatenates actual tokens with **zero padding** (and sorts batches by length on fallback paths), so mixing short and long chunks does not tank indexing throughput.

## 4. Practical checklist before indexing

- **Never split inside tables or code blocks** if you can keep them intact; broken Markdown tables lose column alignment.
- **Check token length against `max_length`**: for Chinese text, 1 character is roughly 0.6–1.0 tokens; for English, 1 word is roughly 1.3 tokens.
- **Store `doc_id`, `heading`, and character offsets** in your vector database payload so you can deduplicate updates and cite exact sources in RAG answers.

Next chapter: [Dense & Sparse Embeddings](./embeddings.md) or jump ahead to [Vector Compression](./compression.md).
