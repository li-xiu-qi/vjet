"""Inference-focused multi-paradigm embedding, ColBERT and reranking engine."""

__version__ = "0.1.0"

__all__ = [
    "Capabilities",
    "BaseEmbedder",
    "BaseReranker",
    "BaseMultimodalEncoder",
    "MultimodalAdapter",
    "register_multimodal_adapter",
    "resolve_multimodal_adapter",
    "list_multimodal_adapters",
    "EmbeddingEngine",
    "HybridOutput",
    "CrossEncoderReranker",
    "MultiModalEncoder",
    "SentenceEncoder",
    "create_server",
    "EmbeddingClient",
    "ModelProfile",
    "register_profile_builder",
    "list_registered_model_types",
    "PackedAdapter",
    "register_packed_adapter",
    "resolve_packed_adapter",
    "list_packed_adapters",
    "OnnxEmbeddingEngine",
    "OnnxReranker",
    "export_onnx_model",
]

_LAZY = {
    "Capabilities": "vjet.interfaces",
    "BaseEmbedder": "vjet.interfaces",
    "BaseReranker": "vjet.interfaces",
    "BaseMultimodalEncoder": "vjet.interfaces",
    "MultimodalAdapter": "vjet.interfaces",
    "register_multimodal_adapter": "vjet.interfaces",
    "resolve_multimodal_adapter": "vjet.interfaces",
    "list_multimodal_adapters": "vjet.interfaces",
    "EmbeddingEngine": "vjet.engine",
    "HybridOutput": "vjet.engine",
    "CrossEncoderReranker": "vjet.rerank",
    "MultiModalEncoder": "vjet.multimodal",
    "SentenceEncoder": "vjet.st_compat",
    "create_server": "vjet.server",
    "EmbeddingClient": "vjet.client",
    "ModelProfile": "vjet.profiles",
    "register_profile_builder": "vjet.profiles",
    "list_registered_model_types": "vjet.profiles",
    "PackedAdapter": "vjet.backends",
    "register_packed_adapter": "vjet.backends",
    "resolve_packed_adapter": "vjet.backends",
    "list_packed_adapters": "vjet.backends",
    "OnnxEmbeddingEngine": "vjet.onnx_backend",
    "OnnxReranker": "vjet.onnx_backend",
    "export_onnx_model": "vjet.onnx_backend",
}


def __getattr__(name: str):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        root_pkg = (exc.name or "").partition(".")[0]
        known = {"torch", "transformers", "huggingface_hub", "numpy", "onnxruntime", "PIL", "peft", "tokenizers"}
        if root_pkg not in known:
            raise
        if module_name == "vjet.onnx_backend":
            extra = "onnx"
        elif module_name == "vjet.multimodal":
            extra = "multimodal"
        else:
            extra = "torch"
        raise ModuleNotFoundError(
            f"{exc}; loading {name!r} needs the '{root_pkg}' package from the '{extra}' extra: "
            f'pip install -e ".[{extra}]"'
        ) from exc

    value = getattr(module, name)
    globals()[name] = value
    return value
