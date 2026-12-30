"""High-level dense, sparse, and ColBERT embedding inference engine."""

from __future__ import annotations

import gc
import json
import os
import threading
from collections.abc import Iterator, Sequence
from typing import Any, Literal, TypedDict

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from vjet.batching import length_sorted_indices
from vjet.interfaces import Capabilities
from vjet.pooling import cls_pool, last_token_pool, mean_pool
from vjet.profiles import ModelProfile, load_local_profile, profile_from_config
from vjet.sparse import aggregate_sparse

__all__ = ["EmbeddingEngine", "HybridOutput"]

_DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

ReturnTensors = Literal["np", "pt"]


class HybridOutput(TypedDict):
    """Outputs of ``EmbeddingEngine.encode_hybrid``.

    ``dense`` is a 2D list, NumPy array, or torch tensor depending on ``return_tensors``.
    ``sparse`` is a list of ``{token_id: weight}`` dicts. ``colbert`` is a list of
    per-sequence 2D values (lists, NumPy arrays, or tensors) of varying token length.
    """

    dense: Any
    sparse: list[dict[int, float]] | None
    colbert: list[Any] | None


def _resolve_head_weights(
    model: str,
    filename: str,
    explicit_path: str | None,
    *,
    local_files_only: bool,
) -> str | None:
    """Locate an auxiliary projection head file locally or via Hugging Face Hub."""
    if explicit_path is not None:
        if not os.path.isfile(explicit_path):
            raise ValueError(f"Weight file not found: {explicit_path}")
        return explicit_path
    local_path = os.path.join(model, filename)
    if os.path.isfile(local_path):
        return local_path
    if os.path.isdir(model):
        return None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    try:
        return hf_hub_download(repo_id=model, filename=filename, local_files_only=local_files_only)
    except (EntryNotFoundError, LocalEntryNotFoundError):
        return None


def _tensor_to_return(tensor: torch.Tensor, return_tensors: ReturnTensors | None) -> Any:
    """Convert a CPU float32 tensor to list / ndarray / tensor without round-trip lists."""
    t_cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if return_tensors == "pt":
        return t_cpu
    if return_tensors == "np":
        return t_cpu.numpy()
    return t_cpu.tolist()


def _validate_output_dimension(output_dimension: int | None, max_dim: int | None) -> None:
    """Validate that ``output_dimension`` is a positive int (not bool) within ``max_dim``."""
    if output_dimension is None:
        return
    if not isinstance(output_dimension, int) or isinstance(output_dimension, bool):
        raise ValueError(f"output_dimension must be an integer (not bool), got {output_dimension!r}")
    if output_dimension < 1 or (max_dim is not None and output_dimension > max_dim):
        limit = f" <= {max_dim}" if max_dim is not None else ""
        raise ValueError(f"output_dimension must satisfy 1 <= output_dimension{limit}, got {output_dimension}")


def _empty_dense_return(return_tensors: ReturnTensors | None) -> Any:
    if return_tensors == "pt":
        return torch.empty((0, 0), dtype=torch.float32)
    if return_tensors == "np":
        import numpy as np

        return np.empty((0, 0), dtype=np.float32)
    return []


def _sparse_special_ids(tokenizer: object) -> set[int]:
    """Collect special token ids to exclude from sparse weights."""
    all_special = getattr(tokenizer, "all_special_ids", None)
    if all_special:
        return {int(t) for t in all_special if t is not None}
    return {
        int(t)
        for t in (
            getattr(tokenizer, "cls_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
        )
        if t is not None
    }


class EmbeddingEngine:
    """Run dense, sparse, and ColBERT inference with a Hugging Face encoder backbone."""

    _supports_return_tensors = True
    thread_safe = True

    def __init__(
        self,
        model: str,
        *,
        device: str = "cuda",
        dtype: str | None = None,
        max_length: int | None = None,
        local_files_only: bool = True,
        sparse_weight_path: str | None = None,
        colbert_weight_path: str | None = None,
        use_fused_norm: bool = False,
        max_batch_size: int = 32,
        trust_remote_code: bool | None = None,
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("device='cuda' requires torch.cuda.is_available(); pass device='cpu' (CLI: --device cpu) on CPU-only machines")
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")

        local_profile: ModelProfile | None = None
        if os.path.isdir(model):
            local_profile = load_local_profile(model, max_length=max_length, dtype=dtype)
        use_trust = (
            trust_remote_code
            if trust_remote_code is not None
            else (local_profile.trust_remote_code if local_profile is not None else False)
        )
        dtype_name = (
            dtype
            if dtype is not None
            else local_profile.dtype
            if local_profile is not None and device.startswith("cuda")
            else "float16"
            if device.startswith("cuda")
            else "float32"
        )
        if dtype_name not in _DTYPE_MAP:
            raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {sorted(_DTYPE_MAP)}")
        torch_dtype = _DTYPE_MAP[dtype_name]

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model, local_files_only=local_files_only, trust_remote_code=use_trust
            )
        except OSError as exc:
            if local_files_only and not os.path.isdir(model):
                raise OSError(
                    f"{exc} (vjet defaults to local_files_only=True; pass local_files_only=False "
                    f"to download {model!r} from Hugging Face Hub, or pass a local model directory)"
                ) from exc
            raise
        self.tokenizer.padding_side = "right"
        self.dtype = torch_dtype
        self.device = device
        self.max_batch_size = int(max_batch_size)
        self._restore_kernels: Any = None
        self._packed_disabled = False
        self._infer_lock = threading.RLock()
        self.model = (
            AutoModel.from_pretrained(
                model,
                local_files_only=local_files_only,
                trust_remote_code=use_trust,
                dtype=torch_dtype,
            )
            .to(device)
            .eval()
        )
        if local_profile is not None:
            self.profile = local_profile
        else:
            st_config = None
            st_path = os.path.join(model, "config_sentence_transformers.json")
            if os.path.isfile(st_path):
                with open(st_path, encoding="utf-8") as f:
                    st_config = json.load(f)
            self.profile = profile_from_config(
                self.model.config.to_dict(),
                model_name=model,
                st_config=st_config,
                max_length=max_length,
                dtype=dtype_name,
            )
        self.max_length = self.profile.max_length if max_length is None else int(max_length)
        if self.max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {self.max_length}")

        self.sparse_linear: torch.nn.Linear | None = None
        need_sparse = (
            self.profile.supports_sparse
            or sparse_weight_path is not None
            or (os.path.isdir(model) and os.path.isfile(os.path.join(model, "sparse_linear.pt")))
        )
        if need_sparse:
            sp_path = _resolve_head_weights(
                model, "sparse_linear.pt", sparse_weight_path, local_files_only=local_files_only
            )
            if sp_path is not None:
                sd = torch.load(sp_path, map_location=device, weights_only=True)
                self.sparse_linear = torch.nn.Linear(sd["weight"].shape[1], 1)
                with torch.no_grad():
                    self.sparse_linear.weight.copy_(sd["weight"])
                    self.sparse_linear.bias.copy_(sd["bias"])
                self.sparse_linear.to(device=device, dtype=self.dtype).eval()

        self.colbert_linear: torch.nn.Linear | None = None
        cb_path = _resolve_head_weights(
            model, "colbert_linear.pt", colbert_weight_path, local_files_only=local_files_only
        )
        if cb_path is not None:
            from vjet.colbert import load_colbert_head

            self.colbert_linear = load_colbert_head(cb_path, device=device, dtype=self.dtype)

        if use_fused_norm and self.profile.family == "qwen3":
            from vjet.kernels.qwen3 import install

            self._restore_kernels = install(self.model, norm=True)

    def _normalize_texts(self, texts: str | Sequence[str], *, allow_empty: bool = True) -> list[str]:
        items = [texts] if isinstance(texts, str) else list(texts)
        for item in items:
            if not isinstance(item, str):
                raise ValueError(f"All texts must be str, got {type(item).__name__}")
            if not allow_empty and not item:
                raise ValueError("Texts must be non-empty strings")
        return items

    def _apply_prefix(self, items: list[str], query: bool, prompt: str | None) -> list[str]:
        if prompt is not None:
            prefix = prompt
        else:
            prefix = self.profile.query_prefix if query else self.profile.document_prefix
        return [prefix + t for t in items] if prefix else items

    def _batch_size(self, batch_size: int | None) -> int:
        bs = self.max_batch_size if batch_size is None else int(batch_size)
        if bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {bs}")
        return bs

    def _iter_batches(
        self, texts: str | Sequence[str], query: bool, prompt: str | None, batch_size: int | None
    ) -> Iterator[list[str]]:
        items = self._normalize_texts(texts, allow_empty=False)
        bs = self._batch_size(batch_size)
        prefixed = self._apply_prefix(items, query, prompt)
        for start in range(0, len(prefixed), bs):
            yield prefixed[start : start + bs]

    @torch.inference_mode()
    def _forward(self, batch_texts: list[str]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        enc = self.tokenizer(
            batch_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        model_inputs = {
            k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")
        }
        with self._infer_lock:
            hidden = self.model(**model_inputs).last_hidden_state
        return hidden, model_inputs

    def _pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooling = self.profile.pooling
        if pooling == "cls":
            return cls_pool(hidden, attention_mask)
        if pooling == "last":
            return last_token_pool(hidden, attention_mask)
        if pooling == "mean":
            return mean_pool(hidden, attention_mask)
        raise ValueError(f"Unsupported pooling mode: {pooling!r}")

    def _sparse_rows(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> list[dict[int, float]]:
        """Aggregate sparse lexical weights per padded batch row (zero weights on padding)."""
        assert self.sparse_linear is not None
        token_w = torch.relu(self.sparse_linear(hidden.to(self.sparse_linear.weight.dtype)).float()).squeeze(-1)
        if attention_mask is not None:
            token_w = token_w * (attention_mask.to(device=token_w.device) != 0)
        return aggregate_sparse(
            input_ids.cpu().tolist(), token_w.cpu().tolist(), _sparse_special_ids(self.tokenizer)
        )

    @property
    def capabilities(self) -> Capabilities:
        """Return declared runtime capabilities for this embedding engine."""
        return Capabilities(
            dense=True,
            sparse=(self.sparse_linear is not None),
            colbert=(self.colbert_linear is not None),
            multi_vector=(self.colbert_linear is not None),
            matryoshka=True,
            custom_prompt=True,
            task_lora=bool(self.profile.adapter),
        )

    def _supports_packed(self) -> bool:
        if not str(self.device).startswith("cuda") or self._packed_disabled:
            return False
        from vjet.backends import has_varlen_attn, resolve_packed_adapter

        if not has_varlen_attn():
            self._packed_disabled = True
            return False
        return resolve_packed_adapter(self.profile) is not None

    def _output_dim_max(self, dense: bool, colbert: bool) -> int | None:
        hidden_size = int(self.model.config.hidden_size)
        if dense and colbert and self.colbert_linear is not None:
            return min(hidden_size, int(self.colbert_linear.out_features))
        if dense:
            return hidden_size
        if colbert and self.colbert_linear is not None:
            return int(self.colbert_linear.out_features)
        return None

    @torch.inference_mode()
    def encode(
        self,
        texts: str | Sequence[str],
        *,
        query: bool = False,
        prompt: str | None = None,
        batch_size: int | None = None,
        normalize: bool | None = None,
        output_dimension: int | None = None,
        use_packed: bool = True,
        max_tokens: int = 8192,
        return_tensors: ReturnTensors | None = None,
    ) -> Any:
        """Encode texts into dense vectors (list, NumPy array, or torch tensor per ``return_tensors``)."""
        _validate_output_dimension(output_dimension, int(self.model.config.hidden_size))
        if use_packed and self._supports_packed():
            return self.encode_hybrid(
                texts,
                query=query,
                prompt=prompt,
                batch_size=batch_size,
                max_tokens=max_tokens,
                normalize=normalize,
                output_dimension=output_dimension,
                dense=True,
                return_tensors=return_tensors,
            )["dense"]

        do_normalize = self.profile.normalize if normalize is None else normalize
        items = self._normalize_texts(texts)
        if not items:
            return _empty_dense_return(return_tensors)
        bs = self._batch_size(batch_size)
        prefixed = self._apply_prefix(items, query, prompt)
        n = len(prefixed)
        order = (
            length_sorted_indices([max(1, len(t)) for t in prefixed], descending=False)
            if n > bs
            else list(range(n))
        )
        pooled_slots: list[torch.Tensor] = [torch.empty(0)] * n
        for start in range(0, n, bs):
            idx_chunk = order[start : start + bs]
            hidden, model_inputs = self._forward([prefixed[i] for i in idx_chunk])
            pooled = self._pool(hidden, model_inputs["attention_mask"]).float()
            if output_dimension is not None:
                pooled = pooled[:, :output_dimension]
            if do_normalize:
                pooled = F.normalize(pooled, p=2, dim=-1)
            for orig_i, row_t in zip(idx_chunk, pooled.cpu()):
                pooled_slots[orig_i] = row_t
        return _tensor_to_return(torch.stack(pooled_slots, dim=0), return_tensors)

    @torch.inference_mode()
    def encode_sparse(
        self, texts: str | Sequence[str], *, query: bool = False, batch_size: int | None = None
    ) -> list[dict[int, float]]:
        """Encode sparse lexical weights ``{token_id: weight}`` per input text."""
        return self.encode_hybrid(texts, query=query, batch_size=batch_size, dense=False, sparse=True)["sparse"]  # type: ignore[return-value]

    @torch.inference_mode()
    def encode_with_sparse(
        self, texts: str | Sequence[str], *, query: bool = False, batch_size: int | None = None
    ) -> tuple[Any, list[dict[int, float]]]:
        """Encode dense and sparse vectors together in one backbone pass per batch."""
        out = self.encode_hybrid(texts, query=query, batch_size=batch_size, dense=True, sparse=True)
        return out["dense"], out["sparse"]  # type: ignore[return-value]

    @torch.inference_mode()
    def encode_colbert(
        self,
        texts: str | Sequence[str],
        *,
        query: bool = False,
        prompt: str | None = None,
        batch_size: int | None = None,
        normalize: bool = True,
        output_dimension: int | None = None,
        use_packed: bool = True,
        max_tokens: int = 8192,
        return_tensors: ReturnTensors | None = None,
    ) -> list[Any]:
        """Encode token-level ColBERT multi-vectors (one 2D value per input text)."""
        out = self.encode_hybrid(
            texts,
            query=query,
            prompt=prompt,
            batch_size=batch_size,
            max_tokens=max_tokens,
            normalize=normalize,
            output_dimension=output_dimension,
            dense=False,
            colbert=True,
            use_packed=use_packed,
            return_tensors=return_tensors,
        )
        return out["colbert"] or []

    def count_tokens(self, texts: str | Sequence[str]) -> int:
        """Count truncated input tokens for HTTP ``usage`` reporting."""
        items = self._normalize_texts(texts)
        if not items:
            return 0
        enc = self.tokenizer(items, truncation=True, max_length=self.max_length)
        return int(sum(len(ids) for ids in enc["input_ids"]))

    @torch.inference_mode()
    def encode_hybrid(
        self,
        texts: str | Sequence[str],
        *,
        query: bool = False,
        prompt: str | None = None,
        batch_size: int | None = None,
        max_tokens: int = 8192,
        normalize: bool | None = None,
        output_dimension: int | None = None,
        dense: bool = True,
        sparse: bool = False,
        colbert: bool = False,
        use_packed: bool = True,
        use_fused_norm: bool = True,
        use_fused_rotary: bool = True,
        use_fused_swiglu: bool = True,
        sort_packs: bool = False,
        return_tensors: ReturnTensors | None = None,
    ) -> HybridOutput:
        """Return dense, sparse and/or ColBERT embeddings from one backbone pass per batch.

        ``return_tensors="pt"`` / ``"np"`` returns tensors / arrays directly without
        converting through Python float lists. ColBERT outputs are always a list of
        per-sequence 2D values because sequences have variable token lengths.
        """
        _validate_output_dimension(output_dimension, self._output_dim_max(dense, colbert))
        if not (dense or sparse or colbert):
            raise ValueError("at least one of dense, sparse, colbert must be True")
        if sparse and self.sparse_linear is None:
            raise ValueError("Sparse embeddings are not supported for this model profile")
        if colbert and self.colbert_linear is None:
            raise ValueError("ColBERT projection head is not loaded (set colbert_weight_path)")
        self._batch_size(batch_size)
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

        if use_packed and self._supports_packed():
            return self._encode_packed_core(
                texts,
                query=query,
                prompt=prompt,
                batch_size=self.max_batch_size if batch_size is None else int(batch_size),
                max_tokens=max_tokens,
                normalize=normalize,
                output_dimension=output_dimension,
                dense=dense,
                sparse=sparse,
                colbert=colbert,
                use_fused_norm=use_fused_norm,
                use_fused_rotary=use_fused_rotary,
                use_fused_swiglu=use_fused_swiglu,
                sort_packs=sort_packs,
                return_tensors=return_tensors,
            )

        from vjet.colbert import encode_colbert_tokens

        items = self._normalize_texts(texts)
        if not items:
            return {
                "dense": _empty_dense_return(return_tensors) if dense else None,
                "sparse": [] if sparse else None,
                "colbert": [] if colbert else None,
            }
        do_normalize = self.profile.normalize if normalize is None else normalize
        bs = self._batch_size(batch_size)
        prefixed = self._apply_prefix(items, query, prompt)
        n = len(prefixed)
        order = (
            length_sorted_indices([max(1, len(t)) for t in prefixed], descending=False)
            if n > bs
            else list(range(n))
        )

        dense_slots: list[torch.Tensor] = [torch.empty(0)] * n
        sparse_slots: list[dict[int, float]] = [{} for _ in range(n)]
        colbert_slots: list[Any] = [None] * n

        for start in range(0, n, bs):
            idx_chunk = order[start : start + bs]
            hidden, model_inputs = self._forward([prefixed[i] for i in idx_chunk])
            mask = model_inputs["attention_mask"]
            if dense:
                pooled = self._pool(hidden, mask).float()
                if output_dimension is not None:
                    pooled = pooled[:, :output_dimension]
                if do_normalize:
                    pooled = F.normalize(pooled, p=2, dim=-1)
                for orig_i, row_t in zip(idx_chunk, pooled.cpu()):
                    dense_slots[orig_i] = row_t
            if sparse:
                rows = self._sparse_rows(hidden, model_inputs["input_ids"], mask)
                for orig_i, row in zip(idx_chunk, rows):
                    sparse_slots[orig_i] = row
            if colbert:
                assert self.colbert_linear is not None
                token_vecs = encode_colbert_tokens(
                    hidden, mask, self.colbert_linear, normalize=do_normalize, output_dimension=output_dimension
                )
                for orig_i, tv in zip(idx_chunk, token_vecs):
                    colbert_slots[orig_i] = _tensor_to_return(tv, return_tensors)

        dense_t = torch.stack(dense_slots, dim=0) if dense else None
        return {
            "dense": _tensor_to_return(dense_t, return_tensors) if dense_t is not None else None,
            "sparse": sparse_slots if sparse else None,
            "colbert": colbert_slots if colbert else None,
        }

    @torch.inference_mode()
    def _encode_packed_core(
        self,
        texts: str | Sequence[str],
        *,
        query: bool = False,
        prompt: str | None = None,
        batch_size: int = 256,
        max_tokens: int = 8192,
        normalize: bool | None = None,
        output_dimension: int | None = None,
        dense: bool = True,
        sparse: bool = False,
        colbert: bool = False,
        use_fused_norm: bool = True,
        use_fused_rotary: bool = True,
        use_fused_swiglu: bool = True,
        sort_packs: bool = False,
        return_tensors: ReturnTensors | None = None,
    ) -> HybridOutput:
        from vjet.backends import call_adapter_forward, resolve_packed_adapter

        _validate_output_dimension(output_dimension, self._output_dim_max(dense, colbert))
        if sparse and self.sparse_linear is None:
            raise ValueError("Sparse embeddings are not supported for this model profile")
        if colbert and self.colbert_linear is None:
            raise ValueError("ColBERT projection head is not loaded (set colbert_weight_path)")
        if batch_size < 1 or max_tokens < 1:
            raise ValueError("batch_size and max_tokens must be >= 1")

        adapter = resolve_packed_adapter(self.profile)
        if adapter is None:
            raise RuntimeError(f"No packed adapter registered for profile {self.profile.model_type!r}")

        items = self._normalize_texts(texts)
        if not items:
            return {
                "dense": _empty_dense_return(return_tensors) if dense else None,
                "sparse": [] if sparse else None,
                "colbert": [] if colbert else None,
            }

        with self._infer_lock:
            hidden_size = int(self.model.config.hidden_size)
            dim_d = output_dimension if output_dimension is not None else hidden_size
            dim_c = (
                output_dimension
                if output_dimension is not None
                else (int(self.colbert_linear.out_features) if self.colbert_linear is not None else 0)
            )
            do_normalize = self.profile.normalize if normalize is None else normalize
            prefixed = self._apply_prefix(items, query, prompt)
            raw = self.tokenizer(
                prefixed, padding=False, truncation=True, max_length=self.max_length, return_attention_mask=False
            )["input_ids"]
            id_lists = [list(ids) for ids in raw]
            n_items = len(items)
            lengths = [max(1, len(ids)) for ids in id_lists]
            order = (
                sorted(range(n_items), key=lambda i: (-lengths[i], i)) if sort_packs else list(range(n_items))
            )

            packs: list[list[int]] = []
            cur: list[int] = []
            cur_tokens = 0
            for idx in order:
                n_tok = lengths[idx]
                if cur and (cur_tokens + n_tok > max_tokens or len(cur) >= batch_size):
                    packs.append(cur)
                    cur = []
                    cur_tokens = 0
                cur.append(idx)
                cur_tokens += n_tok
            if cur:
                packs.append(cur)

            dense_slots: list[torch.Tensor] = [torch.empty(0)] * n_items
            sparse_slots: list[dict[int, float]] = [{} for _ in range(n_items)]
            colbert_slots: list[Any] = [None] * n_items
            special_ids = _sparse_special_ids(self.tokenizer)

            restore = None
            if adapter.install_kernels is not None and (use_fused_norm or use_fused_swiglu):
                restore = adapter.install_kernels(
                    self.model, use_fused_norm=use_fused_norm, use_fused_swiglu=use_fused_swiglu
                )
            pool_only = (
                dense
                and not (sparse and self.sparse_linear is not None)
                and not (colbert and self.colbert_linear is not None)
            )
            try:
                for pack_idx in packs:
                    pack_seqs = [id_lists[i] for i in pack_idx]
                    pack_lens = [len(s) for s in pack_seqs]
                    h = call_adapter_forward(
                        adapter,
                        self.model,
                        self.tokenizer,
                        pack_seqs,
                        max_tokens=max(max_tokens, max(pack_lens)),
                        use_fused_rotary=use_fused_rotary,
                        pool_only=pool_only,
                    )
                    bounds: list[tuple[int, int]] = []
                    pos_acc = 0
                    for ln in pack_lens:
                        bounds.append((pos_acc, pos_acc + ln))
                        pos_acc += ln
                    if dense:
                        if pool_only and h.shape[0] == len(pack_lens):
                            pooled = h[:, :dim_d].float()
                        else:
                            pool_idx = torch.tensor(
                                [b[1] - 1 if adapter.pooling_position == "last" else b[0] for b in bounds],
                                device=h.device,
                                dtype=torch.long,
                            )
                            pooled = h[pool_idx][:, :dim_d].float()
                        if do_normalize:
                            pooled = F.normalize(pooled, p=2, dim=-1)
                        for orig_i, row_t in zip(pack_idx, pooled.cpu()):
                            dense_slots[orig_i] = row_t
                    if sparse and self.sparse_linear is not None:
                        tw = torch.relu(
                            self.sparse_linear(h.to(self.sparse_linear.weight.dtype)).float()
                        ).squeeze(-1).cpu().tolist()
                        for j, orig_i in enumerate(pack_idx):
                            s_i, e_i = bounds[j]
                            sparse_slots[orig_i] = aggregate_sparse(
                                [pack_seqs[j]], [tw[s_i:e_i]], special_ids
                            )[0]
                    if colbert and self.colbert_linear is not None:
                        proj = self.colbert_linear(h.to(self.colbert_linear.weight.dtype))[:, :dim_c].float()
                        if do_normalize:
                            proj = F.normalize(proj, p=2, dim=-1)
                        proj_cpu = proj.cpu()
                        for j, orig_i in enumerate(pack_idx):
                            s_i, e_i = bounds[j]
                            colbert_slots[orig_i] = _tensor_to_return(proj_cpu[s_i:e_i], return_tensors)
            finally:
                if restore is not None:
                    restore()

            dense_t = torch.stack(dense_slots, dim=0) if dense else None
            return {
                "dense": _tensor_to_return(dense_t, return_tensors) if dense_t is not None else None,
                "sparse": sparse_slots if sparse else None,
                "colbert": colbert_slots if colbert else None,
            }

    def __enter__(self) -> "EmbeddingEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release backbone, projection heads, and cached accelerator memory."""
        if self._restore_kernels is not None:
            restore, self._restore_kernels = self._restore_kernels, None
            restore()
        if getattr(self, "model", None) is not None:
            self.model = None
            self.sparse_linear = None
            self.colbert_linear = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
