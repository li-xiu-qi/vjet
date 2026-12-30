# Quickstart

Get embeddings, reranking, and an OpenAI-compatible HTTP server running in minutes. Requires Python **3.10+**.

## 1. Install

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# PyTorch engine (embeddings + reranking)
pip install -e ".[torch]"

# Full recommended stack: Triton kernels + HTTP orjson + zero-PyTorch ONNX
pip install -e ".[torch,kernels,http,onnx]"
```

| Extra | Packages | Unlocks |
|---|---|---|
| `torch` | `torch`, `transformers`, `huggingface-hub`, `numpy` | `EmbeddingEngine`, `CrossEncoderReranker`, `SentenceEncoder` |
| `kernels` | `triton` | Fused CUDA RMSNorm / rotary / SwiGLU kernels |
| `multimodal` | `pillow`, `peft` | `MultiModalEncoder` (`jina-embeddings-v4`) |
| `http` | `orjson` | Fast direct NumPy-to-JSON HTTP responses |
| `onnx` | `onnxruntime`, `tokenizers`, `numpy` | Zero-PyTorch `OnnxEmbeddingEngine` & `OnnxReranker` |
| `export` | `torch`, `transformers`, `onnx`, `onnxruntime` | Exporting HF checkpoints via `export_onnx_model` |

> On ROCm or custom CUDA versions, install the matching `torch` wheel from pytorch.org before `pip install -e ".[torch]"`.

## 2. Choose an entry point

All classes are exported from top-level `vjet` (`from vjet import ...`):

| Goal | Class | Extra | Default `device` |
|---|---|---|---|
| Dense, sparse & ColBERT embeddings | `EmbeddingEngine` | `[torch]` | `cuda` (or `device="cpu"`) |
| Zero-PyTorch CPU / DirectML embeddings | `OnnxEmbeddingEngine` | `[onnx]` | `auto` |
| Cross-encoder & CausalLM reranking | `CrossEncoderReranker` | `[torch]` | `cuda` (or `device="cpu"`) |
| Zero-PyTorch ONNX reranking | `OnnxReranker` | `[onnx]` | `auto` |
| Drop-in Sentence-Transformers migration | `SentenceEncoder` | `[torch]` | `cuda` (or `device="cpu"`) |
| Text + image multimodal embeddings | `MultiModalEncoder` | `[torch,multimodal]` | `cuda` |
| Call a running `vjet serve` over HTTP | `EmbeddingClient` | none (stdlib) | HTTP |

## 3. Embed & rerank in Python

Every engine supports `with` context management (`close()` automatically frees cached memory and restores kernels). Pass `local_files_only=False` to download directly from Hugging Face Hub, or pass a local model directory:

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    dense = eng.encode(["hello world"], query=True)              # list[list[float]]
    hybrid = eng.encode_hybrid(
        ["hello world"],
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="np",
    )

with CrossEncoderReranker(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank("what is vjet", ["vjet is a vector engine", "pasta"], top_k=1)
    # [{"index": 0, "score": ...}] sorted by score descending
```

### Pure CPU quick run (PyTorch or Zero-PyTorch ONNX)

On CPU with PyTorch, pass `device="cpu"`:

```python
from vjet import EmbeddingEngine

with EmbeddingEngine("./bge-m3", device="cpu", local_files_only=True) as eng:
    vecs = eng.encode(["hello"])
```

To run **without PyTorch or `transformers`**, export once with `.[export]` and run anywhere with only `.[onnx]`:

```python
# Export once in a .[export] environment
from vjet import export_onnx_model
export_onnx_model("./bge-m3", "./bge-m3-onnx", quantize_int8=True)
```

```python
# Run in a .[onnx]-only environment (zero PyTorch)
from vjet import OnnxEmbeddingEngine
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["hello"], return_tensors="np")  # np.ndarray (1, dim)
```

> `OnnxEmbeddingEngine` auto-selects quantized files (`model_int8.onnx`) if present; pass `onnx_path="./bge-m3-onnx/model.onnx"` to run FP32 explicitly.

### Drop-in Sentence-Transformers migration

```python
from vjet import SentenceEncoder

with SentenceEncoder("./bge-m3", device="cpu", local_files_only=True) as st:
    emb = st.encode(["hello", "world"], convert_to_numpy=True)
    sim = st.similarity(emb[:1], emb[1:])
```

## 4. Launch an OpenAI-compatible HTTP server & CLI

```bash
# Encode or rerank directly from the terminal
vjet encode --model ./bge-m3 --text "hello" --device cpu --local-files-only
vjet rerank --model ./bge-reranker-v2-m3 --query "what is vjet" \
  --doc "vjet is a vector engine" --doc "pasta" --top-k 1 --device cpu --local-files-only

# Start OpenAI / TEI / Cohere-compatible HTTP server
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 \
  --host 0.0.0.0 --port 8000 --api-key "sk-my-secret"
```

Call the server with `curl`, the official OpenAI SDK, or VJet's zero-dependency `EmbeddingClient`:

```bash
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Authorization: Bearer sk-my-secret" \
  -H "Content-Type: application/json" \
  -d '{"input": "hello", "model": "default"}'
```

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["hello"], openai=True)
    top = client.rerank("what is vjet", ["doc A", "doc B"], top_k=1, return_text=True)
```

## Next steps

- **Hybrid RAG, Qwen3-Reranker & Multimodal**: [Task Guides](./guides.md)
- **Full HTTP endpoints & OpenAI SDK**: [HTTP API Guide](./http-api.md)
- **Performance tuning, offline mirrors & troubleshooting**: [Deployment & Tuning](./deployment.md)
- **Complete Python & CLI signatures**: [API & CLI Reference](./reference.md)
