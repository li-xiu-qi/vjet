# Architecture

VJet is designed around one goal: **maximize vector and reranking throughput per gigabyte of memory without inheriting an autoregressive LLM serving stack**.

![VJet four-layer architecture](/architecture-diagram.jpg)

## Why VJet is 3.4x faster with 84% less VRAM

Standard embedding pipelines leave most of the GPU idle for three reasons:

1. **Padding waste on variable-length batches**: real RAG corpora mix 20-token titles with 800-token chunks. Standard padded batching pads every sequence in a batch to the longest item, burning quadratic attention FLOPs and activation memory on pad tokens.
2. **Kernel launch & memory bandwidth overhead**: unfused RMSNorm, rotary embeddings, and SwiGLU issue dozens of tiny elementwise kernels per layer, bottlenecking small embedding models (`0.3B - 1.5B`) on memory bandwidth.
3. **LLM serving runtime bloat**: general LLM engines reserve gigabytes for KV cache pools and spend 45+ seconds initializing generation schedulers that single-pass encoders never use.

VJet eliminates all three in a focused four-layer stack.

## Layer 1: Declarative Model Profiles & Batching

- **`profiles.py` (`ModelProfile`)**: encodes each model family's exact pooling mode (`cls`, `mean`, `last`), attention direction (bidirectional vs causal), query/document prefixes, default dtype, and normalization in an immutable dataclass.
- **Zero-fork extensibility**: call `register_profile_builder(model_type, builder)` to plug in new architectures without editing core code. Unlisted models that include `1_Pooling/config.json` work automatically via generic fallback.
- **`batching.py`**: groups texts by length and token budget (`max_tokens`) so every GPU forward pass runs near full utilization and restores exact input ordering afterwards.

## Layer 2: Execution Backends & Kernel Acceleration (Speed Core)

- **Declarative `PackedAdapter` registry (`backends.py`)**: `resolve_packed_adapter(profile)` dispatches eligible architectures (`qwen3`, `qwen2`, CLS `xlm-roberta`) to packed execution with zero hardcoded `if/elif` chains.
- **Padding-free CUDA `varlen_attn` + Fused Triton kernels (`varlen.py`, `kernels/qwen3.py`)**: concatenates all sequences in a token-budgeted pack into a single flat tensor with `cu_seqlens`, eliminating pad tokens completely. On Qwen3, fused Triton RMSNorm, rotary, and SwiGLU kernels double throughput again (from `329.9` to `731.7 texts/s` on GB10) while cutting peak VRAM from `10.1 GB` to `1.5 GB`.
- **Automatic hardware adaptation**: on AMD ROCm or CPU where `varlen_attn` is unavailable, VJet automatically uses length-sorted padded execution (with AOTriton on ROCm).
- **Zero-PyTorch ONNX Runtime (`onnx_backend.py`)**: `OnnxEmbeddingEngine` and `OnnxReranker` pair `onnxruntime` with Rust `tokenizers.Tokenizer`, disabling `enable_mem_pattern` to prevent arena spikes on variable-length text and sizing `intra_op_num_threads` to physical CPU cores.

## Layer 3: Pooling & Vector Postprocessing

- **`pooling.py`**: extracts CLS, mean, or last-token vectors directly from packed flat tensors (`cu_seqlens`) or padded batches.
- **`sparse.py`**: computes lexical token weights (`aggregate_sparse`) and inner-product scoring (`sparse_dot`) in pure Python stdlib so downstream pipelines can score without importing PyTorch.
- **`colbert.py`**: projects token hidden states into ColBERT multi-vectors (`encode_colbert_tokens`) and computes late-interaction `maxsim_score`. Because dense, sparse, and ColBERT share the same backbone pass in `encode_hybrid`, you pay the transformer cost only once.

## Layer 4: Public Interfaces, CLI & HTTP Serving

- **Python APIs (`engine.py`, `rerank.py`, `multimodal.py`, `st_compat.py`)**: thread-safe (`threading.RLock`), context-managed (`with ... as eng:`), supporting direct NumPy (`return_tensors="np"`) and PyTorch (`"pt"`) outputs to avoid Python float-list conversion overhead.
- **HTTP Server (`server.py`) & Client (`client.py`)**: pure-stdlib `ThreadingHTTPServer` over HTTP/1.1 keep-alive exposing OpenAI `/v1/embeddings`, TEI `/embed` and `/rerank`, Cohere/Jina `/v1/rerank`, plus `/health`, `/info`, `/metrics`, and `/v1/models`. With optional `orjson`, NumPy arrays serialize directly into HTTP responses (`+21%` to `+32%` HTTP throughput).
