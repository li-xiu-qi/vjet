"""Layer 2 lightweight ONNX Runtime backend for single-machine CPU / DirectML / GPU inference.

Designed for zero-PyTorch runtime deployments (desktop apps, CPU servers, INT8 quantization,
and Windows DirectML) while reusing Layer 1 ``ModelProfile`` semantics and ``server``.
"""

from __future__ import annotations

import math
import os
import shutil
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vjet.backends import resolve_onnx_providers
from vjet.interfaces import Capabilities
from vjet.profiles import ModelProfile, load_local_profile

__all__ = [
    "OnnxEmbeddingEngine",
    "OnnxReranker",
    "resolve_onnx_providers",
    "find_onnx_model_file",
    "export_onnx_model",
]

_DEFAULT_ONNX_CANDIDATES = (
    "model_quantized.onnx",
    "model_int8.onnx",
    "model_fp16.onnx",
    "model.onnx",
    "onnx/model_quantized.onnx",
    "onnx/model_int8.onnx",
    "onnx/model_fp16.onnx",
    "onnx/model.onnx",
)


def find_onnx_model_file(model_dir: str, explicit_path: str | None = None) -> str:
    """Locate an ``.onnx`` model file inside ``model_dir`` or validate ``explicit_path``."""
    if explicit_path is not None:
        if not os.path.isfile(explicit_path):
            raise ValueError(f"ONNX model file not found: {explicit_path}")
        return explicit_path
    root = Path(model_dir)
    for rel in _DEFAULT_ONNX_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return str(candidate)
    raise ValueError(
        f"No ONNX model file found in {model_dir!r}; vjet ONNX engines take a local directory "
        "containing model.onnx and tokenizer.json, not a bare Hub repo id. Create one first with "
        "export_onnx_model(<local_hf_model_dir>, <output_dir>) (pip install -e '.[export]'); "
        f"checked filenames: {', '.join(_DEFAULT_ONNX_CANDIDATES)}"
    )


def _pool_numpy(hidden: np.ndarray, attention_mask: np.ndarray, pooling: str) -> np.ndarray:
    """Apply CLS, mean, or last-token pooling over ``(batch, seq, hidden)`` arrays."""
    h = hidden.astype(np.float32, copy=False)
    if pooling == "cls":
        return h[:, 0, :]
    if pooling == "mean":
        mask = attention_mask.astype(np.float32)[..., None]
        denom = np.clip(mask.sum(axis=1), 1e-9, None)
        return (h * mask).sum(axis=1) / denom
    if pooling == "last":
        seq_len = attention_mask.shape[1]
        pos = np.arange(seq_len, dtype=np.int64)[None, :]
        last_idx = (pos * (attention_mask != 0).astype(np.int64)).max(axis=1)
        return h[np.arange(h.shape[0]), last_idx, :]
    raise ValueError(f"Unsupported pooling mode: {pooling!r}")


def _default_physical_cores() -> int:
    """Return physical CPU core count without third-party dependencies (avoids HT contention)."""
    try:
        if os.path.isfile("/proc/cpuinfo"):
            pairs: set[tuple[str, str]] = set()
            phys = core = None
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":", 1)[1].strip()
                    elif not line.strip():
                        if phys is not None and core is not None:
                            pairs.add((phys, core))
                        phys = core = None
            if pairs:
                return len(pairs)
    except OSError:
        pass
    logical = os.cpu_count() or 2
    return max(1, logical // 2) if logical >= 4 else logical


def _load_rust_tokenizer(
    model_dir: str, max_length: int, *, enable_padding: bool
) -> tuple[Any, int]:
    """Load ``tokenizers.Tokenizer`` from local tokenizer.json without importing transformers."""
    tok_json = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json):
        return None, 0
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None, 0

    ft = Tokenizer.from_file(tok_json)
    ft.enable_truncation(max_length=max_length)
    if enable_padding:
        pad_id = _first_token_id(ft, ("[PAD]", "<pad>", "<|endoftext|>"), 0)
        ft.enable_padding(pad_id=pad_id, pad_token="[PAD]", pad_type_id=0)
    else:
        ft.no_padding()
    return ft, _first_token_id(ft, ("[PAD]", "<pad>", "<|endoftext|>"), 0)


def _first_token_id(ft: Any, candidates: tuple[str, ...], default: int) -> int:
    for tok in candidates:
        tid = ft.token_to_id(tok)
        if tid is not None:
            return int(tid)
    return default


def _load_hf_tokenizer(model: str, *, local_files_only: bool) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "ONNX tokenizer.json not found (or Rust 'tokenizers' package missing). "
            "Install with: pip install 'vjet[onnx]' (or install 'transformers' as fallback)"
        ) from exc
    return AutoTokenizer.from_pretrained(model, local_files_only=local_files_only)


def _l2_normalize_np(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class OnnxEmbeddingEngine:
    """Zero-PyTorch-runtime embedding engine backed by ONNX Runtime."""

    _supports_return_tensors = True

    def __init__(
        self,
        model: str,
        *,
        onnx_path: str | None = None,
        device: str = "auto",
        max_length: int | None = None,
        max_batch_size: int = 32,
        intra_op_num_threads: int | None = None,
        local_files_only: bool = True,
    ) -> None:
        import onnxruntime as ort

        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")

        self.model_dir = model
        self.onnx_path = find_onnx_model_file(model, onnx_path)
        self.profile: ModelProfile = load_local_profile(model, max_length=max_length)
        self.max_length = self.profile.max_length if max_length is None else int(max_length)
        self.max_batch_size = int(max_batch_size)
        self._lock = threading.RLock()

        self._fast_tok, self._pad_id = _load_rust_tokenizer(
            model, self.max_length, enable_padding=False
        )
        self.tokenizer: Any = None
        if self._fast_tok is None:
            self.tokenizer = _load_hf_tokenizer(model, local_files_only=local_files_only)
            self.tokenizer.padding_side = "right"
            self._pad_id = int(self.tokenizer.pad_token_id or 0)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Variable-length text batches rarely reuse shape memory plans; disabling mem_pattern speeds up allocation
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.inter_op_num_threads = 1
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        else:
            sess_opts.intra_op_num_threads = _default_physical_cores()

        self.providers = resolve_onnx_providers(device)
        self.session = ort.InferenceSession(
            self.onnx_path, sess_options=sess_opts, providers=self.providers
        )
        self.active_providers = list(self.session.get_providers())
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._output_names = [self.session.get_outputs()[0].name]

    @property
    def capabilities(self) -> Capabilities:
        """Return declared runtime capabilities for this ONNX embedding engine."""
        return Capabilities(
            dense=True,
            sparse=False,
            colbert=False,
            matryoshka=True,
            custom_prompt=True,
        )

    def count_tokens(self, texts: str | Sequence[str]) -> int:
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return 0
        if self._fast_tok is not None:
            return int(sum(len(e.ids) for e in self._fast_tok.encode_batch(items)))
        enc = self.tokenizer(items, truncation=True, max_length=self.max_length)
        return int(sum(len(ids) for ids in enc["input_ids"]))

    def encode(
        self,
        texts: str | Sequence[str],
        *,
        query: bool = False,
        prompt: str | None = None,
        batch_size: int | None = None,
        max_batch_tokens: int = 4096,
        normalize: bool | None = None,
        output_dimension: int | None = None,
        sort_by_length: bool = True,
        return_tensors: str | None = None,
    ) -> Any:
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return np.empty((0, 0), dtype=np.float32) if return_tensors == "np" else []

        prefix = (
            prompt
            if prompt is not None
            else (self.profile.query_prefix if query else self.profile.document_prefix)
        )
        prefixed = [prefix + t for t in items] if prefix else items
        bs = self.max_batch_size if batch_size is None else int(batch_size)
        n = len(prefixed)

        chunks: list[np.ndarray] = []
        order: list[int] | None = None
        with self._lock:
            if self._fast_tok is not None:
                # Rust batch tokenize once, then sort by exact token length & pack under token budget
                encs = self._fast_tok.encode_batch(prefixed)
                if sort_by_length and n > 1:
                    order = sorted(range(n), key=lambda i: len(encs[i].ids))
                    ordered_encs = [encs[i] for i in order]
                else:
                    ordered_encs = encs
                need_tti = "token_type_ids" in self._input_names
                start = 0
                while start < n:
                    end = start + 1
                    max_l = len(ordered_encs[start].ids)
                    while end < n and (end - start) < bs:
                        cand_l = max(max_l, len(ordered_encs[end].ids))
                        if max_batch_tokens > 0 and (end - start + 1) * cand_l > max_batch_tokens:
                            break
                        max_l = cand_l
                        end += 1
                    batch_e = ordered_encs[start:end]
                    start = end
                    b_sz = len(batch_e)
                    input_ids = np.full((b_sz, max_l), self._pad_id, dtype=np.int64)
                    attn_mask = np.zeros((b_sz, max_l), dtype=np.int64)
                    for row_i, e in enumerate(batch_e):
                        ln = len(e.ids)
                        input_ids[row_i, :ln] = e.ids
                        attn_mask[row_i, :ln] = e.attention_mask
                    ort_inputs: dict[str, np.ndarray] = {
                        "input_ids": input_ids,
                        "attention_mask": attn_mask,
                    }
                    if need_tti:
                        tti = np.zeros((b_sz, max_l), dtype=np.int64)
                        for row_i, e in enumerate(batch_e):
                            tti[row_i, : len(e.type_ids)] = e.type_ids
                        ort_inputs["token_type_ids"] = tti
                    hidden = self.session.run(self._output_names, ort_inputs)[0]
                    pooled = (
                        hidden.astype(np.float32, copy=False)
                        if hidden.ndim == 2
                        else _pool_numpy(hidden, attn_mask, self.profile.pooling)
                    )
                    chunks.append(pooled)
            else:
                order = sorted(range(n), key=lambda i: len(prefixed[i])) if (sort_by_length and n > bs) else None
                ordered = [prefixed[i] for i in order] if order is not None else prefixed
                for start in range(0, n, bs):
                    batch_texts = ordered[start : start + bs]
                    enc = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="np",
                    )
                    ort_inputs = {
                        k: v.astype(np.int64, copy=False)
                        for k, v in enc.items()
                        if k in self._input_names
                    }
                    if "token_type_ids" in self._input_names and "token_type_ids" not in ort_inputs:
                        ort_inputs["token_type_ids"] = np.zeros_like(ort_inputs["input_ids"])
                    hidden = self.session.run(self._output_names, ort_inputs)[0]
                    pooled = (
                        hidden.astype(np.float32, copy=False)
                        if hidden.ndim == 2
                        else _pool_numpy(hidden, enc["attention_mask"], self.profile.pooling)
                    )
                    chunks.append(pooled)

        merged = np.concatenate(chunks, axis=0)
        if order is not None:
            inv = np.empty(n, dtype=np.int64)
            inv[np.asarray(order, dtype=np.int64)] = np.arange(n, dtype=np.int64)
            merged = merged[inv]

        if output_dimension is not None:
            if output_dimension <= 0 or output_dimension > merged.shape[1]:
                raise ValueError(f"output_dimension must be in (0, {merged.shape[1]}]")
            merged = merged[:, :output_dimension]

        do_norm = self.profile.normalize if normalize is None else normalize
        if do_norm:
            merged = _l2_normalize_np(merged)
        merged = np.ascontiguousarray(merged, dtype=np.float32)

        if return_tensors == "np":
            return merged
        if return_tensors == "pt":
            import torch

            return torch.from_numpy(merged)
        return merged.tolist()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.session = None


class OnnxReranker:
    """Zero-PyTorch-runtime cross-encoder reranker backed by ONNX Runtime."""

    def __init__(
        self,
        model: str,
        *,
        onnx_path: str | None = None,
        device: str = "auto",
        max_length: int = 512,
        intra_op_num_threads: int | None = None,
        local_files_only: bool = True,
    ) -> None:
        import onnxruntime as ort

        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        self.onnx_path = find_onnx_model_file(model, onnx_path)
        self.max_length = int(max_length)
        self._lock = threading.RLock()
        self._fast_tok, self._pad_id = _load_rust_tokenizer(
            model, self.max_length, enable_padding=True
        )
        self.tokenizer: Any = None
        if self._fast_tok is None:
            self.tokenizer = _load_hf_tokenizer(model, local_files_only=local_files_only)
            self.tokenizer.padding_side = "right"

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.inter_op_num_threads = 1
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        else:
            sess_opts.intra_op_num_threads = _default_physical_cores()

        self.providers = resolve_onnx_providers(device)
        self.session = ort.InferenceSession(
            self.onnx_path, sess_options=sess_opts, providers=self.providers
        )
        self.active_providers = list(self.session.get_providers())
        self._input_names = {inp.name for inp in self.session.get_inputs()}

    def score(
        self,
        query: str,
        documents: Sequence[str],
        *,
        batch_size: int = 16,
        sort_by_length: bool = True,
    ) -> list[float]:
        if not documents:
            return []
        n = len(documents)
        order = sorted(range(n), key=lambda i: len(documents[i])) if (sort_by_length and n > batch_size) else list(range(n))
        scores = [0.0] * n
        with self._lock:
            for start in range(0, n, batch_size):
                batch_idx = order[start : start + batch_size]
                batch_docs = [documents[i] for i in batch_idx]
                if self._fast_tok is not None:
                    encs = self._fast_tok.encode_batch([(query, d) for d in batch_docs])
                    width = max(len(e.ids) for e in encs)
                    input_ids = np.full((len(encs), width), self._pad_id, dtype=np.int64)
                    attn_mask = np.zeros((len(encs), width), dtype=np.int64)
                    tti = np.zeros((len(encs), width), dtype=np.int64)
                    for row_i, e in enumerate(encs):
                        ln = len(e.ids)
                        input_ids[row_i, :ln] = e.ids
                        attn_mask[row_i, :ln] = e.attention_mask
                        tti[row_i, :ln] = e.type_ids
                    ort_inputs = {"input_ids": input_ids, "attention_mask": attn_mask}
                    if "token_type_ids" in self._input_names:
                        ort_inputs["token_type_ids"] = tti
                else:
                    enc = self.tokenizer(
                        [query] * len(batch_docs),
                        batch_docs,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="np",
                    )
                    ort_inputs = {
                        k: v.astype(np.int64, copy=False)
                        for k, v in enc.items()
                        if k in self._input_names
                    }
                if "token_type_ids" in self._input_names and "token_type_ids" not in ort_inputs:
                    ort_inputs["token_type_ids"] = np.zeros_like(ort_inputs["input_ids"])
                logits = self.session.run(None, ort_inputs)[0].reshape(-1).astype(np.float32)
                for orig_idx, val in zip(batch_idx, logits.tolist()):
                    if not math.isfinite(val):
                        raise RuntimeError(f"Non-finite ONNX reranker logit: {val}")
                    scores[orig_idx] = float(val)
        return scores

    @property
    def capabilities(self) -> Capabilities:
        """Return declared runtime capabilities for this ONNX reranker."""
        return Capabilities(rerank=True, instruction=False)

    def rank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        scores = self.score(query, documents, batch_size=batch_size)
        ranked = [{"index": i, "score": s} for i, s in enumerate(scores)]
        ranked.sort(key=lambda item: (-item["score"], item["index"]))
        return ranked if top_k is None else ranked[:top_k]

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.session = None


def export_onnx_model(
    model_dir: str,
    output_dir: str,
    *,
    task: str = "feature-extraction",
    opset: int = 17,
    quantize_int8: bool = False,
    local_files_only: bool = True,
) -> dict[str, str]:
    """Export a Hugging Face encoder or sequence-classification reranker to ONNX (+ optional INT8).

    ``model_dir`` may be a local checkpoint directory or a Hugging Face Hub repo id (resolved via
    ``snapshot_download``). Models above 2 GB keep weights in a single ``model.onnx.data`` sidecar;
    ``quantize_int8=True`` also writes a self-contained ``model_int8.onnx``. Inference afterwards
    only needs ``onnxruntime``. Requires ``torch``, ``onnx``, and ``onnxruntime`` at export time.
    """
    import tempfile

    import onnx
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if os.path.isdir(model_dir):
        src_root = Path(model_dir)
    else:
        from huggingface_hub import snapshot_download

        src_root = Path(snapshot_download(model_dir, local_files_only=local_files_only))

    tok = AutoTokenizer.from_pretrained(str(src_root), local_files_only=True)
    if task == "sequence-classification":
        model = AutoModelForSequenceClassification.from_pretrained(
            str(src_root), local_files_only=True, dtype=torch.float32
        ).eval()
        dummy = tok(["query"], ["document text"], return_tensors="pt")
        out_names = ["logits"]
        dyn_axes = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}}
    else:
        model = AutoModel.from_pretrained(
            str(src_root), local_files_only=True, dtype=torch.float32
        ).eval()
        dummy = tok(["sample embedding text"], return_tensors="pt")
        out_names = ["last_hidden_state"]
        dyn_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        }

    in_names = ["input_ids", "attention_mask"]
    args_tuple: tuple[Any, ...] = (dummy["input_ids"], dummy["attention_mask"])
    if "token_type_ids" in dummy:
        in_names.append("token_type_ids")
        args_tuple = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
        dyn_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module, keys: list[str], is_cls: bool) -> None:
            super().__init__()
            self.inner = inner
            self.keys = keys
            self.is_cls = is_cls

        def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
            out = self.inner(**dict(zip(self.keys, tensors)))
            return out.logits if self.is_cls else out.last_hidden_state

    fp32_path = str(out_root / "model.onnx")
    wrapper = _Wrapper(model, in_names, task == "sequence-classification")
    # Export into a scratch subdir first so torch >2 GB external-tensor shards never pollute output_dir;
    # then write either a single self-contained .onnx or one consolidated model.onnx.data sidecar.
    with tempfile.TemporaryDirectory(dir=out_root) as tmp_dir:
        raw_path = str(Path(tmp_dir) / "model.onnx")
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                args_tuple,
                raw_path,
                input_names=in_names,
                output_names=out_names,
                dynamic_axes=dyn_axes,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )
        proto = onnx.load(raw_path)
        weight_bytes = sum(len(t.raw_data) for t in proto.graph.initializer)
        if weight_bytes >= 2_000_000_000:
            onnx.save_model(
                proto,
                fp32_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="model.onnx.data",
                size_threshold=1024,
                convert_attribute=False,
            )
            os.chmod(out_root / "model.onnx.data", 0o644)
        else:
            onnx.save_model(proto, fp32_path, save_as_external_data=False)

    # Copy tokenizer / profile metadata so output_dir is self-contained
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "sentencepiece.bpe.model",
        "config_sentence_transformers.json",
    ):
        src_f = src_root / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_root / fname)
    pool_dir = src_root / "1_Pooling"
    if pool_dir.is_dir():
        shutil.copytree(pool_dir, out_root / "1_Pooling", dirs_exist_ok=True)

    exported = {"fp32": fp32_path}
    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = str(out_root / "model_int8.onnx")
        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
        exported["int8"] = int8_path
    return exported
