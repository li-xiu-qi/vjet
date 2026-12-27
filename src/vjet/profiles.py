"""Declarative model profile registry describing pooling, prompts, and runtime defaults."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ModelProfile",
    "ProfileBuilder",
    "profile_from_config",
    "load_local_profile",
    "register_profile_builder",
    "list_registered_model_types",
]


@dataclass(frozen=True)
class ModelProfile:
    """Immutable configuration describing how to embed with a model."""

    name: str
    family: str
    model_type: str
    pooling: str
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True
    supports_sparse: bool = False
    causal: bool = False
    dtype: str = "float16"
    max_length: int = 1024
    adapter: str | None = None
    trust_remote_code: bool = False


ProfileBuilder = Callable[
    [dict[str, Any], str, dict[str, Any] | None, dict[str, Any] | None, int, str | None, bool],
    ModelProfile,
]

_PROFILE_BUILDERS: dict[str, ProfileBuilder] = {}


def register_profile_builder(model_type: str, builder: ProfileBuilder) -> None:
    """Register a profile builder for a Hugging Face ``model_type``."""
    if not isinstance(model_type, str) or not model_type:
        raise ValueError("model_type must be a non-empty string")
    _PROFILE_BUILDERS[model_type] = builder


def list_registered_model_types() -> list[str]:
    """Return sorted model_type keys currently registered."""
    return sorted(_PROFILE_BUILDERS.keys())


def _prompt_prefixes(
    st_config: dict[str, Any] | None,
    default_query: str,
    default_document: str,
) -> tuple[str, str]:
    """Extract query and document prefixes from sentence-transformers prompts."""
    prompts = (st_config or {}).get("prompts") or {}
    return (
        prompts.get("query", default_query),
        prompts.get("document", default_document),
    )


def _infer_pooling(pooling_config: dict[str, Any] | None, default: str = "mean") -> str:
    """Infer pooling mode from sentence-transformers ``1_Pooling/config.json``."""
    cfg = pooling_config or {}
    if cfg.get("pooling_mode_lasttoken"):
        return "last"
    if cfg.get("pooling_mode_mean_tokens") and not cfg.get("pooling_mode_cls_token"):
        return "mean"
    if cfg.get("pooling_mode_cls_token") and not cfg.get("pooling_mode_mean_tokens"):
        return "cls"
    if cfg.get("pooling_mode_mean_tokens"):
        return "mean"
    if cfg.get("pooling_mode_cls_token"):
        return "cls"
    return default


def _build_xlmr(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    search_name = f"{config.get('_name_or_path', '')} {name}".lower()
    auto_map = config.get("auto_map") or {}
    if "bge-m3" in search_name:
        return ModelProfile(
            name=name, family="bge-m3", model_type="xlm-roberta", pooling="cls",
            supports_sparse=True, dtype=dtype or "float16", max_length=max_length,
            trust_remote_code=trust_remote_code,
        )
    if "jina" in search_name or any("jina" in str(v).lower() for v in auto_map.values()):
        return ModelProfile(
            name=name, family="jina-v3", model_type="xlm-roberta", pooling="mean",
            dtype=dtype or "bfloat16", max_length=max_length, adapter="retrieval.query",
            trust_remote_code=trust_remote_code,
        )
    pooling = _infer_pooling(pooling_config, default="cls")
    return ModelProfile(
        name=name, family="generic", model_type="xlm-roberta", pooling=pooling,
        dtype=dtype or "float16", max_length=max_length, trust_remote_code=trust_remote_code,
    )


def _build_bert(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    search_name = f"{config.get('_name_or_path', '')} {name}".lower()
    family = "bge" if "bge" in search_name else "generic"
    pooling = _infer_pooling(pooling_config, default="mean")
    q_pref, d_pref = _prompt_prefixes(st_config, "", "")
    return ModelProfile(
        name=name, family=family, model_type=str(config.get("model_type", "bert")),
        pooling=pooling, query_prefix=q_pref, document_prefix=d_pref,
        dtype=dtype or "float16", max_length=max_length, trust_remote_code=trust_remote_code,
    )


def _build_qwen3(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    q_pref, d_pref = _prompt_prefixes(
        st_config,
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    )
    return ModelProfile(
        name=name, family="qwen3", model_type="qwen3", pooling="last", causal=True,
        query_prefix=q_pref, document_prefix=d_pref, dtype=dtype or "float16",
        max_length=max_length, trust_remote_code=trust_remote_code,
    )


def _build_qwen2(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    q_pref, d_pref = _prompt_prefixes(st_config, "", "")
    return ModelProfile(
        name=name, family="qwen2", model_type="qwen2", pooling="last", causal=True,
        query_prefix=q_pref, document_prefix=d_pref, dtype=dtype or "float16",
        max_length=max_length, trust_remote_code=trust_remote_code,
    )


def _build_gemma(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    pooling = _infer_pooling(pooling_config, default="mean")
    q_pref, d_pref = _prompt_prefixes(
        st_config,
        "task: search result | query: ",
        "title: none | text: ",
    )
    return ModelProfile(
        name=name, family="embeddinggemma", model_type=str(config.get("model_type")),
        pooling=pooling, causal=(pooling == "last"), query_prefix=q_pref,
        document_prefix=d_pref, dtype=dtype or "bfloat16", max_length=max_length,
        trust_remote_code=trust_remote_code,
    )


def _build_jina_v5(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    hidden_size = int(config.get("hidden_size", 0))
    family = "jina-v5-small" if hidden_size >= 1024 else "jina-v5-nano"
    q_pref, d_pref = _prompt_prefixes(st_config, "Query: ", "Document: ")
    return ModelProfile(
        name=name, family=family, model_type="jina_embeddings_v5", pooling="last",
        causal=hidden_size >= 1024, query_prefix=q_pref, document_prefix=d_pref,
        dtype=dtype or "bfloat16", max_length=max_length, adapter="retrieval",
        trust_remote_code=trust_remote_code,
    )


def _build_modernbert(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    pooling = _infer_pooling(pooling_config, default="mean")
    q_pref, d_pref = _prompt_prefixes(st_config, "", "")
    return ModelProfile(
        name=name, family="modernbert", model_type="modernbert", pooling=pooling,
        causal=False, query_prefix=q_pref, document_prefix=d_pref,
        dtype=dtype or "bfloat16", max_length=max_length,
        trust_remote_code=trust_remote_code,
    )


def _build_nomic_gte(
    config: dict[str, Any],
    name: str,
    st_config: dict[str, Any] | None,
    pooling_config: dict[str, Any] | None,
    max_length: int,
    dtype: str | None,
    trust_remote_code: bool,
) -> ModelProfile:
    model_type = str(config.get("model_type"))
    search_name = f"{config.get('_name_or_path', '')} {name}".lower()
    family = "nomic" if "nomic" in search_name or model_type == "nomic_bert" else "gte"
    default_pool = "cls" if family == "gte" else "mean"
    pooling = _infer_pooling(pooling_config, default=default_pool)
    q_pref, d_pref = _prompt_prefixes(
        st_config,
        "search_query: " if family == "nomic" else "",
        "search_document: " if family == "nomic" else "",
    )
    return ModelProfile(
        name=name, family=family, model_type=model_type, pooling=pooling,
        causal=False, query_prefix=q_pref, document_prefix=d_pref,
        dtype=dtype or "float16", max_length=max_length,
        trust_remote_code=trust_remote_code,
    )


# Built-in model_type registry
register_profile_builder("xlm-roberta", _build_xlmr)
register_profile_builder("bert", _build_bert)
register_profile_builder("mpnet", _build_bert)
register_profile_builder("qwen3", _build_qwen3)
register_profile_builder("qwen2", _build_qwen2)
register_profile_builder("gemma3_text", _build_gemma)
register_profile_builder("gemma2", _build_gemma)
register_profile_builder("gemma", _build_gemma)
register_profile_builder("jina_embeddings_v5", _build_jina_v5)
register_profile_builder("modernbert", _build_modernbert)
register_profile_builder("nomic_bert", _build_nomic_gte)
register_profile_builder("new", _build_nomic_gte)


def profile_from_config(
    config: dict,
    *,
    model_name: str = "",
    st_config: dict | None = None,
    pooling_config: dict | None = None,
    max_length: int | None = None,
    dtype: str | None = None,
) -> ModelProfile:
    """Build a ModelProfile from a Hugging Face config and optional metadata."""
    if max_length is not None and max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")

    model_type = config.get("model_type")
    architectures = config.get("architectures") or []
    auto_map = config.get("auto_map") or {}
    trust_remote_code = bool(auto_map)
    resolved_max_length = 1024 if max_length is None else max_length
    name = model_name or str(config.get("_name_or_path", ""))

    if model_type is None and any("XLMRoberta" in str(a) for a in architectures):
        model_type = "xlm-roberta"

    if isinstance(model_type, str) and model_type in _PROFILE_BUILDERS:
        return _PROFILE_BUILDERS[model_type](
            config, name, st_config, pooling_config, resolved_max_length, dtype, trust_remote_code
        )

    # Generic fallback for any unknown model_type that supplies 1_Pooling/config.json
    if isinstance(model_type, str) and model_type and pooling_config:
        pooling = _infer_pooling(pooling_config, default="mean")
        q_pref, d_pref = _prompt_prefixes(st_config, "", "")
        return ModelProfile(
            name=name,
            family="generic",
            model_type=model_type,
            pooling=pooling,
            query_prefix=q_pref,
            document_prefix=d_pref,
            causal=(pooling == "last"),
            dtype=dtype or "float16",
            max_length=resolved_max_length,
            trust_remote_code=trust_remote_code,
        )

    raise ValueError(f"Unsupported model_type: {model_type!r}")


def load_local_profile(
    directory: str,
    *,
    max_length: int | None = None,
    dtype: str | None = None,
) -> ModelProfile:
    """Load a ModelProfile from local model config files in ``directory``."""
    root = Path(directory)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))

    st_path = root / "config_sentence_transformers.json"
    st_config = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else None

    pooling_path = root / "1_Pooling" / "config.json"
    if pooling_path.is_file():
        pooling_config = json.loads(pooling_path.read_text(encoding="utf-8"))
    elif config.get("model_type") == "bert" and "bge" in f"{config.get('_name_or_path', '')} {directory}".lower():
        pooling_config = {"pooling_mode_cls_token": True}
    else:
        pooling_config = None

    return profile_from_config(
        config,
        model_name=str(directory),
        st_config=st_config,
        pooling_config=pooling_config,
        max_length=max_length,
        dtype=dtype,
    )
