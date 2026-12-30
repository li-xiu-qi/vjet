"""Multimodal text and image embeddings backed by jina-embeddings-v4."""

import base64
import io
import os
import sys
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

from vjet.interfaces import Capabilities, resolve_multimodal_adapter, resolve_output_dimension

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class MultiModalEncoder:
    """Encode texts and images with jina-embeddings-v4."""

    def __init__(
        self,
        model_path: str = "jinaai/jina-embeddings-v4",
        device: str = "cuda",
        dtype: str = "bfloat16",
        task: str = "retrieval",
        max_length: int = 8192,
        peft_path: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        if not isinstance(dtype, str) or dtype not in _DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPES)}")
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
            raise ValueError("max_length must be a positive integer")

        if peft_path and peft_path not in sys.path:
            sys.path.insert(0, peft_path)

        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
            dtype=_DTYPES[dtype],
        ).to(device).eval()

        task_names = getattr(model.config, "task_names", None)
        if isinstance(task_names, (list, tuple)) and task not in task_names:
            raise ValueError(f"Unsupported task {task!r}; expected one of {list(task_names)}")

        self.model: Any = model
        self.model_path = model_path
        self.adapter = resolve_multimodal_adapter(model_path)
        self.task = task
        self.max_length = max_length
        self.device = device
        self._supported_tasks: tuple[str, ...] = (
            tuple(str(t) for t in task_names) if isinstance(task_names, (list, tuple)) else ()
        )

    @property
    def capabilities(self) -> Capabilities:
        """Return declared runtime capabilities for this multimodal encoder."""
        adapter = self.adapter
        return Capabilities(
            dense=True,
            multimodal=True,
            multi_vector=(adapter.supports_multi_vector if adapter else True),
            matryoshka=(adapter.supports_matryoshka if adapter else True),
            task_lora=bool(self._supported_tasks) or (adapter.supports_task_lora if adapter else False),
            supported_tasks=self._supported_tasks,
        )

    @torch.no_grad()
    def encode_text(
        self,
        texts: str | list[str],
        *,
        task: str | None = None,
        normalize: bool = True,
        output_dimension: int | None = None,
        truncate_dim: int | None = None,
        batch_size: int = 8,
        multi_vector: bool = False,
    ) -> list[list[float]] | list[list[list[float]]]:
        """Encode a single string or a list of strings into embeddings."""
        model = self._require_model()
        eff_dim = resolve_output_dimension(output_dimension, truncate_dim)
        effective_task = self._validate_call(task, eff_dim, batch_size)
        if isinstance(texts, str):
            items = [texts]
        elif isinstance(texts, list):
            if not all(isinstance(t, str) for t in texts):
                raise ValueError("texts must contain only strings")
            items = list(texts)
        else:
            raise ValueError("texts must be a str or a list of str")
        if not items:
            return []

        if self.adapter and self.adapter.encode_text_fn is not None:
            raw = self.adapter.encode_text_fn(
                model,
                items,
                task=effective_task,
                max_length=self.max_length,
                batch_size=batch_size,
                multi_vector=multi_vector,
                output_dimension=eff_dim,
            )
        else:
            raw = model.encode_text(
                items,
                task=effective_task,
                max_length=self.max_length,
                batch_size=batch_size,
                return_multivector=multi_vector,
                return_numpy=True,
                truncate_dim=eff_dim,
            )
        return self._format_output(raw, len(items), multi_vector, normalize)

    @torch.no_grad()
    def encode_images(
        self,
        images: list[Any],
        *,
        task: str | None = None,
        normalize: bool = True,
        output_dimension: int | None = None,
        truncate_dim: int | None = None,
        batch_size: int = 8,
        multi_vector: bool = False,
    ) -> list[list[float]] | list[list[list[float]]]:
        """Encode local paths, base64 strings/data URLs, or PIL.Image objects."""
        model = self._require_model()
        eff_dim = resolve_output_dimension(output_dimension, truncate_dim)
        effective_task = self._validate_call(task, eff_dim, batch_size)
        if not isinstance(images, list) or not images:
            raise ValueError("images must be a non-empty list")

        pil_images = [self._load_image(item) for item in images]
        if self.adapter and self.adapter.encode_images_fn is not None:
            raw = self.adapter.encode_images_fn(
                model,
                pil_images,
                task=effective_task,
                batch_size=batch_size,
                multi_vector=multi_vector,
                output_dimension=eff_dim,
            )
        else:
            raw = model.encode_image(
                pil_images,
                task=effective_task,
                batch_size=batch_size,
                return_multivector=multi_vector,
                return_numpy=True,
                truncate_dim=eff_dim,
            )
        return self._format_output(raw, len(pil_images), multi_vector, normalize)

    def __enter__(self) -> "MultiModalEncoder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the model reference and clear cached CUDA memory."""
        self.model = None
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _require_model(self) -> Any:
        if self.model is None:
            raise RuntimeError("MultiModalEncoder has been closed")
        return self.model

    def _validate_call(
        self, task: str | None, truncate_dim: int | None, batch_size: int
    ) -> str:
        model = self._require_model()
        effective_task = task or self.task
        task_names = getattr(model.config, "task_names", None)
        if isinstance(task_names, (list, tuple)) and effective_task not in task_names:
            raise ValueError(f"Unsupported task {effective_task!r}; expected one of {list(task_names)}")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if truncate_dim is not None and (
            not isinstance(truncate_dim, int) or isinstance(truncate_dim, bool) or truncate_dim <= 0
        ):
            raise ValueError("truncate_dim must be None or a positive integer")
        return effective_task

    @staticmethod
    def _load_image(source: Any) -> Image.Image:
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if not isinstance(source, str) or not source:
            raise ValueError("Each image must be a non-empty string or a PIL.Image")
        try:
            if source.startswith("data:"):
                _, sep, payload = source.partition(",")
                if not sep:
                    raise ValueError("Malformed data URL")
                raw_bytes = base64.b64decode(payload)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    return img.convert("RGB")
            if os.path.isfile(source):
                with Image.open(source) as img:
                    return img.convert("RGB")
            raw_bytes = base64.b64decode(source)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return img.convert("RGB")
        except (OSError, ValueError, SyntaxError) as exc:
            raise ValueError(f"Cannot decode image input: {exc}") from exc

    @staticmethod
    def _format_output(
        raw: Any, n_inputs: int, multi_vector: bool, normalize: bool
    ) -> list[Any]:
        arrays = MultiModalEncoder._as_item_arrays(raw, n_inputs, multi_vector)
        if len(arrays) != n_inputs:
            raise ValueError(
                f"Model returned {len(arrays)} embeddings for {n_inputs} inputs"
            )

        results: list[Any] = []
        for arr in arrays:
            arr = arr.astype(np.float32, copy=False)
            if multi_vector:
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                elif arr.ndim > 2:
                    arr = arr.reshape(-1, arr.shape[-1])
                if normalize:
                    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
                    arr = arr / np.where(norms > 0.0, norms, 1.0)
            else:
                arr = arr.reshape(-1)
                if normalize:
                    norm = float(np.linalg.norm(arr))
                    if norm > 0.0:
                        arr = arr / norm
            results.append(arr.tolist())
        return results

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", dtype=torch.float32).numpy()
        return np.asarray(value, dtype=np.float32)

    @staticmethod
    def _as_item_arrays(raw: Any, n_inputs: int, multi_vector: bool) -> list[np.ndarray]:
        to_np = MultiModalEncoder._to_numpy
        if isinstance(raw, (np.ndarray, torch.Tensor)):
            arr = to_np(raw)
            if arr.ndim == 0:
                return [arr.reshape(1)]
            if arr.ndim == 1:
                return [arr]
            if multi_vector and arr.ndim == 2:
                return [arr]
            return [arr[i] for i in range(arr.shape[0])]

        if isinstance(raw, (list, tuple)):
            if not raw:
                return []
            first = to_np(raw[0])
            if not multi_vector:
                if first.ndim == 0:
                    return [to_np(raw)]
                return [to_np(x) for x in raw]
            if first.ndim <= 1 and len(raw) != n_inputs:
                return [to_np(raw)]
            return [to_np(x) for x in raw]

        return [to_np(raw)]
