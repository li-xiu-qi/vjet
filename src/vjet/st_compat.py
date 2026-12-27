"""Lightweight Sentence-Transformers-compatible wrapper around EmbeddingEngine."""

from __future__ import annotations

import numpy as np

from vjet.engine import EmbeddingEngine

__all__ = ["SentenceEncoder"]


class SentenceEncoder:
    """Sentence-Transformers-style convenience interface over EmbeddingEngine."""

    def __init__(
        self,
        model: str,
        device: str = "cuda",
        max_length: int | None = None,
        local_files_only: bool = True,
        **engine_kwargs,
    ) -> None:
        self.engine = EmbeddingEngine(
            model,
            device=device,
            max_length=max_length,
            local_files_only=local_files_only,
            **engine_kwargs,
        )
        self.max_seq_length = self.engine.max_length

    def encode(
        self,
        sentences: str | list[str],
        prompt: str | None = None,
        batch_size: int | None = None,
        normalize_embeddings: bool | None = False,
        truncate_dim: int | None = None,
        convert_to_numpy: bool = True,
    ) -> np.ndarray | list[float] | list[list[float]]:
        """Encode a single string or a sequence of strings."""
        raw = self.engine.encode(
            sentences,
            prompt=prompt,
            batch_size=batch_size,
            normalize=False if normalize_embeddings is None else normalize_embeddings,
            output_dimension=truncate_dim,
        )
        if isinstance(sentences, str):
            vector = raw[0] if raw else []
            if convert_to_numpy:
                return np.asarray(vector, dtype=np.float32)
            return list(vector)

        if not raw:
            return np.empty((0, 0), dtype=np.float32) if convert_to_numpy else []
        if convert_to_numpy:
            return np.asarray(raw, dtype=np.float32)
        return [list(row) for row in raw]

    def similarity(self, a, b) -> np.ndarray:
        """Compute pairwise cosine similarity matrix as float32."""
        arr_a = self._as_2d_float32(a, "a")
        arr_b = self._as_2d_float32(b, "b")
        eps = np.float32(1e-12)
        norm_a = np.maximum(np.linalg.norm(arr_a, axis=1, keepdims=True), eps)
        norm_b = np.maximum(np.linalg.norm(arr_b, axis=1, keepdims=True), eps)
        a_norm = arr_a / norm_a
        b_norm = arr_b / norm_b
        return np.asarray(a_norm @ b_norm.T, dtype=np.float32)

    @staticmethod
    def _as_2d_float32(x, name: str) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 1D or 2D array of vectors, got shape {arr.shape}")
        return arr

    def __enter__(self) -> "SentenceEncoder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release engine resources."""
        self.engine.close()
