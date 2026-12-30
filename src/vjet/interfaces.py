"""Thin paradigm protocols, capability introspection, and multimodal adapter registry.

This module has zero third-party runtime dependencies so applications, tests, and
integrations can type-check against ``BaseEmbedder``, ``BaseReranker``, and
``BaseMultimodalEncoder`` or register custom ``MultimodalAdapter`` plugins without
importing PyTorch or ONNX Runtime.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "Capabilities",
    "BaseEmbedder",
    "BaseReranker",
    "BaseMultimodalEncoder",
    "MultimodalAdapter",
    "register_multimodal_adapter",
    "resolve_multimodal_adapter",
    "list_multimodal_adapters",
    "resolve_output_dimension",
]


@dataclass(frozen=True)
class Capabilities:
    """Read-only capability snapshot declared by a VJet engine instance.

    Separates generic inference features (``dense``, ``custom_prompt``,
    ``matryoshka``) from model-specific extensions (``sparse``, ``colbert``,
    ``instruction``, ``task_lora``) so callers can inspect support at runtime
    instead of guessing by model name.
    """

    dense: bool = False
    sparse: bool = False
    colbert: bool = False
    rerank: bool = False
    multimodal: bool = False
    multi_vector: bool = False
    matryoshka: bool = False
    custom_prompt: bool = False
    instruction: bool = False
    task_lora: bool = False
    supported_tasks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["supported_tasks"] = list(self.supported_tasks)
        return data


@runtime_checkable
class BaseEmbedder(Protocol):
    """Thin contract shared by PyTorch (``EmbeddingEngine``) and ONNX (``OnnxEmbeddingEngine``)."""

    @property
    def capabilities(self) -> Capabilities: ...

    def encode(
        self,
        texts: str | Sequence[str],
        *,
        query: bool = False,
        prompt: str | None = None,
        batch_size: int | None = None,
        output_dimension: int | None = None,
        return_tensors: Any = None,
    ) -> Any: ...

    def close(self) -> None: ...

    def __enter__(self) -> BaseEmbedder: ...

    def __exit__(self, *exc: object) -> None: ...


@runtime_checkable
class BaseReranker(Protocol):
    """Thin contract shared by ``CrossEncoderReranker`` and ``OnnxReranker``."""

    @property
    def capabilities(self) -> Capabilities: ...

    def score(
        self,
        query: str,
        documents: Sequence[str],
        *,
        batch_size: int = 32,
        sort_by_length: bool = True,
    ) -> list[float]: ...

    def rank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        batch_size: int = 32,
        sort_by_length: bool = True,
    ) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...

    def __enter__(self) -> BaseReranker: ...

    def __exit__(self, *exc: object) -> None: ...


@runtime_checkable
class BaseMultimodalEncoder(Protocol):
    """Thin contract for multimodal text + image encoders."""

    @property
    def capabilities(self) -> Capabilities: ...

    def encode_text(
        self,
        texts: str | list[str],
        *,
        normalize: bool = True,
        output_dimension: int | None = None,
        batch_size: int = 8,
        multi_vector: bool = False,
    ) -> list[list[float]] | list[list[list[float]]]: ...

    def encode_images(
        self,
        images: list[Any],
        *,
        normalize: bool = True,
        output_dimension: int | None = None,
        batch_size: int = 8,
        multi_vector: bool = False,
    ) -> list[list[float]] | list[list[list[float]]]: ...

    def close(self) -> None: ...

    def __enter__(self) -> BaseMultimodalEncoder: ...

    def __exit__(self, *exc: object) -> None: ...


@dataclass(frozen=True)
class MultimodalAdapter:
    """Declarative plugin bridging a multimodal model family into ``MultiModalEncoder``."""

    name: str
    model_patterns: tuple[str, ...]
    supports_task_lora: bool = False
    supports_multi_vector: bool = False
    supports_matryoshka: bool = False
    encode_text_fn: Callable[..., Any] | None = None
    encode_images_fn: Callable[..., Any] | None = None


_MULTIMODAL_ADAPTERS: dict[str, MultimodalAdapter] = {}


def register_multimodal_adapter(name: str, adapter: MultimodalAdapter) -> None:
    """Register a custom ``MultimodalAdapter`` by unique name."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if not isinstance(adapter, MultimodalAdapter):
        raise TypeError("adapter must be a MultimodalAdapter instance")
    _MULTIMODAL_ADAPTERS[name] = adapter


def list_multimodal_adapters() -> list[str]:
    """Return sorted registered multimodal adapter names."""
    return sorted(_MULTIMODAL_ADAPTERS.keys())


def resolve_multimodal_adapter(model_name_or_path: str) -> MultimodalAdapter | None:
    """Match a registered ``MultimodalAdapter`` against a model id or local path."""
    needle = (model_name_or_path or "").lower()
    for adapter in _MULTIMODAL_ADAPTERS.values():
        if any(pat.lower() in needle for pat in adapter.model_patterns):
            return adapter
    return None


def resolve_output_dimension(
    output_dimension: int | None,
    truncate_dim: int | None,
) -> int | None:
    """Unify ``output_dimension`` (preferred) and legacy alias ``truncate_dim``."""
    for label, val in (("output_dimension", output_dimension), ("truncate_dim", truncate_dim)):
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val <= 0):
            raise ValueError(f"{label} must be None or a positive integer")
    if output_dimension is not None and truncate_dim is not None and output_dimension != truncate_dim:
        raise ValueError(
            f"Conflicting output_dimension={output_dimension} and truncate_dim={truncate_dim}; "
            "pass only output_dimension"
        )
    return output_dimension if output_dimension is not None else truncate_dim


register_multimodal_adapter(
    "jina-v4",
    MultimodalAdapter(
        name="jina-v4",
        model_patterns=("jina-embeddings-v4",),
        supports_task_lora=True,
        supports_multi_vector=True,
        supports_matryoshka=True,
    ),
)
