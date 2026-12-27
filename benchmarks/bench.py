"""Benchmark throughput of Hugging Face and EmbeddingEngine inference backends."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

__all__ = [
    "build_synthetic_texts",
    "benchmark_hf",
    "benchmark_engine",
    "main",
]

_WORD_BANK: tuple[str, ...] = (
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and", "cat",
    "runs", "through", "green", "forest", "under", "bright", "morning", "sky", "while",
    "birds", "sing", "softly", "near", "quiet", "river", "water", "flows", "gently",
    "past", "old", "stone", "bridge", "people", "walk", "along", "path", "talking",
    "about", "books", "music", "science", "history", "future", "ideas", "travel",
    "across", "mountains", "valleys", "cities", "villages", "ocean", "waves", "shine",
    "golden", "light", "warm", "wind", "blows", "from", "distant", "land", "where",
    "flowers", "bloom", "every", "spring", "children", "play", "games", "laugh",
    "together", "learning", "new", "things", "each", "day", "brings", "chance",
    "discover", "something", "wonderful", "about", "world", "around", "us", "time",
    "moves", "forward", "seasons", "change", "leaves", "fall", "snow", "covers",
    "ground", "winter", "returns", "again", "sun", "rises", "east", "sets", "west",
)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _validate_common(num_texts: int, batch_size: int, max_length: int, warmup: int) -> None:
    """Validate shared benchmark size parameters."""
    if num_texts < 1:
        raise ValueError(f"num_texts must be >= 1, got {num_texts}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")


def _sync_cuda(device: str) -> None:
    """Synchronize CUDA device when benchmarking on GPU."""
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def build_synthetic_texts(
    num_texts: int,
    *,
    min_words: int = 12,
    max_words: int = 96,
    seed: int = 0,
) -> list[str]:
    """Generate a deterministic corpus of synthetic English sentences."""
    if num_texts < 0:
        raise ValueError(f"num_texts must be >= 0, got {num_texts}")
    if min_words < 1:
        raise ValueError(f"min_words must be >= 1, got {min_words}")
    if max_words < min_words:
        raise ValueError(
            f"max_words ({max_words}) must be >= min_words ({min_words})"
        )

    rng = random.Random(seed)
    corpus: list[str] = []
    for _ in range(num_texts):
        n_words = rng.randint(min_words, max_words)
        corpus.append(" ".join(rng.choice(_WORD_BANK) for _ in range(n_words)))
    return corpus


def _pool_hidden(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Pool last hidden states into sentence embeddings."""
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom
    # last non-pad token for right padding
    indices = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
    batch_idx = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[batch_idx, indices]


def benchmark_hf(
    model: str,
    *,
    batch_size: int = 16,
    num_texts: int = 128,
    max_length: int = 512,
    device: str = "cuda",
    warmup: int = 2,
    dtype: str = "float16",
    pooling: str = "auto",
    local_files_only: bool = True,
) -> dict:
    """Benchmark a Hugging Face model and return throughput statistics."""
    _validate_common(num_texts, batch_size, max_length, warmup)
    if pooling not in ("auto", "cls", "mean", "last"):
        raise ValueError(f"Unsupported pooling mode: {pooling!r}")

    resolved_dtype = "float16" if dtype is None else dtype
    if resolved_dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    torch_dtype = (
        torch.float32
        if device.startswith("cpu")
        else _DTYPE_MAP[resolved_dtype]
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model, local_files_only=local_files_only
    )
    tokenizer.padding_side = "right"
    net = (
        AutoModel.from_pretrained(
            model, local_files_only=local_files_only, dtype=torch_dtype
        )
        .to(device)
        .eval()
    )

    model_type = getattr(net.config, "model_type", None)
    effective_pooling = pooling
    if effective_pooling == "auto":
        effective_pooling = "cls" if model_type in ("bert", "xlm-roberta") else "last"

    texts = build_synthetic_texts(num_texts)
    batches = [texts[i : i + batch_size] for i in range(0, num_texts, batch_size)]

    def run_batch(batch_texts: list[str]) -> int:
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        attention_mask = inputs["attention_mask"]
        with torch.inference_mode():
            outputs = net(**inputs)
            hidden = outputs.last_hidden_state
            pooled = _pool_hidden(hidden, attention_mask, effective_pooling)
            F.normalize(pooled.float(), p=2, dim=-1)
        return int(attention_mask.sum().item())

    for i in range(warmup):
        run_batch(batches[i % len(batches)])
    _sync_cuda(device)

    total_tokens = 0
    start = time.perf_counter()
    for batch_texts in batches:
        total_tokens += run_batch(batch_texts)
    _sync_cuda(device)
    elapsed = time.perf_counter() - start

    return {
        "backend": "hf",
        "model": str(model),
        "num_texts": num_texts,
        "batch_size": batch_size,
        "max_length": max_length,
        "wall_sec": round(elapsed, 4),
        "texts_per_sec": round(num_texts / elapsed, 2),
        "tokens_per_sec": round(total_tokens / elapsed, 2),
    }


def _count_engine_tokens(
    engine: Any,
    batches: list[list[str]],
    max_length: int,
) -> int:
    """Count real tokens across batches using engine facilities when available."""
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is not None and callable(tokenizer):
        total = 0
        for batch_texts in batches:
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            mask = encoded["attention_mask"]
            if hasattr(mask, "sum"):
                total += int(mask.sum().item())
            else:
                total += sum(sum(row) for row in mask)
        return total

    count_tokens = getattr(engine, "count_tokens", None)
    if callable(count_tokens):
        total = 0
        for batch_texts in batches:
            n = count_tokens(batch_texts)
            total += int(n)
        return total

    return sum(len(text.split()) for batch_texts in batches for text in batch_texts)


def benchmark_engine(
    model: str,
    *,
    batch_size: int = 16,
    num_texts: int = 128,
    max_length: int = 512,
    device: str = "cuda",
    warmup: int = 2,
    dtype: str | None = None,
    local_files_only: bool = True,
) -> dict:
    """Benchmark EmbeddingEngine and return throughput statistics."""
    _validate_common(num_texts, batch_size, max_length, warmup)

    src_dir = Path(__file__).resolve().parent.parent / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from vjet.engine import EmbeddingEngine

    engine = EmbeddingEngine(
        model,
        device=device,
        dtype=dtype,
        max_length=max_length,
        local_files_only=local_files_only,
    )

    texts = build_synthetic_texts(num_texts)
    batches = [texts[i : i + batch_size] for i in range(0, num_texts, batch_size)]

    for i in range(warmup):
        engine.encode(batches[i % len(batches)])
    _sync_cuda(device)

    start = time.perf_counter()
    for batch_texts in batches:
        engine.encode(batch_texts)
    _sync_cuda(device)
    elapsed = time.perf_counter() - start

    total_tokens = _count_engine_tokens(engine, batches, max_length)

    return {
        "backend": "engine",
        "model": str(model),
        "num_texts": num_texts,
        "batch_size": batch_size,
        "max_length": max_length,
        "wall_sec": round(elapsed, 4),
        "texts_per_sec": round(num_texts / elapsed, 2),
        "tokens_per_sec": round(total_tokens / elapsed, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI benchmark and print a single-line JSON result."""
    parser = argparse.ArgumentParser(
        description="Benchmark embedding inference throughput."
    )
    parser.add_argument("--model", required=True, help="Model name or local path.")
    parser.add_argument(
        "--backend", choices=["hf", "engine"], default="engine", help="Backend to benchmark."
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-texts", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--json-out", default=None, help="Optional path to write result JSON.")

    args = parser.parse_args(argv)
    if args.num_texts < 1:
        parser.error("--num-texts must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    if args.backend == "hf":
        result = benchmark_hf(
            args.model,
            batch_size=args.batch_size,
            num_texts=args.num_texts,
            max_length=args.max_length,
            device=args.device,
            warmup=args.warmup,
            dtype=args.dtype if args.dtype is not None else "float16",
        )
    else:
        result = benchmark_engine(
            args.model,
            batch_size=args.batch_size,
            num_texts=args.num_texts,
            max_length=args.max_length,
            device=args.device,
            warmup=args.warmup,
            dtype=args.dtype,
        )

    payload = json.dumps(result)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")

    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
