"""Execution backend and packed varlen adapter registry (Layer 2).

Separates model-specific packed forward passes and hardware kernel hooks
from the high-level ``EmbeddingEngine`` orchestration layer. Third-party
adapters registered via ``register_packed_adapter`` are dispatched purely by
their declared ``model_types`` / ``name`` and guard fields, without editing
this module.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vjet.profiles import ModelProfile

__all__ = [
    "PackedAdapter",
    "register_packed_adapter",
    "get_packed_adapter",
    "resolve_packed_adapter",
    "list_packed_adapters",
    "has_varlen_attn",
    "call_adapter_forward",
    "resolve_onnx_providers",
]


@dataclass(frozen=True)
class PackedAdapter:
    """Adapter contract for a packed variable-length attention architecture.

    Attributes:
        name: Unique registry key (e.g. ``"qwen3"``).
        pooling_position: ``"last"`` for causal models or ``"first"`` for CLS models.
        forward_pack: Callable ``(model, tokenizer, id_lists, *, use_fused_rotary) -> Tensor``
            returning ``(total_tokens, hidden_size)`` hidden states for concatenated
            unpadded sequences.
        model_types: Optional explicit ``config.json`` ``model_type`` values this
            adapter handles. When empty, the adapter matches ``profile.family == name``
            or ``profile.model_type == name``.
        pooling: Optional required pooling mode (e.g. ``"cls"`` for bidirectional XLM-R).
        supports_remote_code: Set ``False`` to skip models using ``trust_remote_code``.
        install_kernels: Optional callable ``(model, *, use_fused_norm, use_fused_swiglu)``
            that patches kernels on the model instance and returns a restore callable.
        supports_fused_rotary: Whether ``forward_pack`` can use a fused rotary kernel.
    """

    name: str
    pooling_position: str
    forward_pack: Callable[..., Any]
    model_types: tuple[str, ...] = field(default_factory=tuple)
    pooling: str | None = None
    supports_remote_code: bool = True
    install_kernels: Callable[..., Callable[[], None] | None] | None = None
    supports_fused_rotary: bool = False

    def matches(self, profile: ModelProfile) -> bool:
        """Return True if this adapter can run the given model profile."""
        if self.model_types:
            if profile.model_type not in self.model_types:
                return False
        elif profile.family != self.name and profile.model_type != self.name:
            return False
        if self.pooling is not None and profile.pooling != self.pooling:
            return False
        if not self.supports_remote_code and profile.trust_remote_code:
            return False
        return True


_PACKED_ADAPTERS: dict[str, PackedAdapter] = {}
_BUILTINS_LOADED = False
_VARLEN_AVAILABLE: bool | None = None


def _ensure_builtin_adapters() -> None:
    """Import built-in adapter module lazily so non-CUDA stdlib usage never loads torch."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    # 保护用户在懒加载触发前已注册的同名 adapter，不被内置模块顶层注册覆盖
    preexisting = dict(_PACKED_ADAPTERS)
    try:
        import vjet.varlen  # noqa: F401
    except ImportError:
        # Runtime lacks torch / varlen_attn: custom adapters registered manually still work.
        pass
    for name, adapter in preexisting.items():
        _PACKED_ADAPTERS[name] = adapter


def has_varlen_attn() -> bool:
    """Return True if PyTorch ``varlen_attn`` is importable in this runtime."""
    global _VARLEN_AVAILABLE
    if _VARLEN_AVAILABLE is None:
        try:
            from torch.nn.attention.varlen import varlen_attn  # noqa: F401

            _VARLEN_AVAILABLE = True
        except ImportError:
            _VARLEN_AVAILABLE = False
    return _VARLEN_AVAILABLE


def register_packed_adapter(name: str, adapter: PackedAdapter) -> None:
    """Register or replace a packed varlen forward adapter under ``name``."""
    if not isinstance(name, str) or not name:
        raise ValueError("adapter name must be a non-empty string")
    if adapter.pooling_position not in ("first", "last"):
        raise ValueError("adapter pooling_position must be 'first' or 'last'")
    _PACKED_ADAPTERS[name] = adapter


def get_packed_adapter(name: str) -> PackedAdapter:
    """Fetch a registered packed adapter by name."""
    _ensure_builtin_adapters()
    if name not in _PACKED_ADAPTERS:
        raise ValueError(f"Unsupported packed adapter: {name!r}")
    return _PACKED_ADAPTERS[name]


def list_packed_adapters() -> list[str]:
    """Return sorted names of registered packed adapters."""
    _ensure_builtin_adapters()
    return sorted(_PACKED_ADAPTERS.keys())


def resolve_packed_adapter(profile: ModelProfile) -> PackedAdapter | None:
    """Resolve the registered packed adapter matching ``profile``, or ``None`` for padded fallback."""
    _ensure_builtin_adapters()
    for adapter in _PACKED_ADAPTERS.values():
        if adapter.matches(profile):
            return adapter
    return None


_SIG_KWARGS_CACHE: dict[int, tuple[bool, bool, bool]] = {}


def call_adapter_forward(
    adapter: PackedAdapter,
    model: Any,
    tokenizer: Any,
    pack: Any,
    *,
    max_tokens: int,
    use_fused_rotary: bool = True,
    pool_only: bool = False,
) -> Any:
    """Invoke ``adapter.forward_pack`` honoring optional keyword support (cached per callable)."""
    import inspect

    key = id(adapter.forward_pack)
    flags = _SIG_KWARGS_CACHE.get(key)
    if flags is None:
        params = inspect.signature(adapter.forward_pack).parameters
        has_varkw = any(p.kind == p.VAR_KEYWORD for p in params.values())
        flags = (
            "use_fused_rotary" in params or has_varkw,
            "max_tokens" in params or has_varkw,
            "pool_only" in params or has_varkw,
        )
        _SIG_KWARGS_CACHE[key] = flags
    kwargs: dict[str, Any] = {}
    if flags[0]:
        kwargs["use_fused_rotary"] = use_fused_rotary and adapter.supports_fused_rotary
    if flags[1]:
        kwargs["max_tokens"] = max_tokens
    if flags[2]:
        kwargs["pool_only"] = pool_only
    return adapter.forward_pack(model, tokenizer, pack, **kwargs)

def resolve_onnx_providers(
    device: str = "auto",
    available_providers: Sequence[str] | None = None,
) -> list[str]:
    """Select ONNX Runtime execution providers based on ``device`` and availability."""
    if available_providers is None:
        import onnxruntime as ort

        avail = list(ort.get_available_providers())
    else:
        avail = list(available_providers)

    dev = (device or "auto").lower()
    if dev == "cpu":
        return ["CPUExecutionProvider"]
    if dev.startswith("cuda"):
        return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
    if dev == "rocm":
        return [p for p in ("ROCMExecutionProvider", "MIGraphXExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
    if dev in ("dml", "directml"):
        return [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]

    # auto: pick best accelerator present, always keeping CPU fallback
    preferred = (
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    )
    chosen = [p for p in preferred if p in avail]
    return chosen or ["CPUExecutionProvider"]
