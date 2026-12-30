"""Stdlib-only contract tests for base paradigm protocols, Capabilities, and MultimodalAdapter."""

from __future__ import annotations

import unittest

import vjet
from vjet import (
    BaseEmbedder,
    BaseMultimodalEncoder,
    BaseReranker,
    Capabilities,
    MultimodalAdapter,
    list_multimodal_adapters,
    register_multimodal_adapter,
    resolve_multimodal_adapter,
)
from vjet.interfaces import resolve_output_dimension


class _StubEmbedder:
    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(dense=True, matryoshka=True, custom_prompt=True)

    def encode(
        self,
        texts,
        *,
        query=False,
        prompt=None,
        batch_size=None,
        output_dimension=None,
        return_tensors=None,
    ):
        return [[0.0]]

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _StubReranker:
    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(rerank=True, instruction=True)

    def score(self, query, documents, *, batch_size=32, sort_by_length=True):
        return [0.5 for _ in documents]

    def rank(self, query, documents, *, top_k=None, batch_size=32, sort_by_length=True):
        return [{"index": 0, "score": 0.5}]

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _StubMultimodal:
    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(
            dense=True,
            multimodal=True,
            multi_vector=True,
            matryoshka=True,
            task_lora=True,
            supported_tasks=("retrieval", "code"),
        )

    def encode_text(
        self,
        texts,
        *,
        normalize=True,
        output_dimension=None,
        batch_size=8,
        multi_vector=False,
    ):
        return [[0.0]]

    def encode_images(
        self,
        images,
        *,
        normalize=True,
        output_dimension=None,
        batch_size=8,
        multi_vector=False,
    ):
        return [[0.0]]

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class InterfacesAndAdapterTests(unittest.TestCase):
    def test_top_level_exports(self) -> None:
        for name in (
            "Capabilities",
            "BaseEmbedder",
            "BaseReranker",
            "BaseMultimodalEncoder",
            "MultimodalAdapter",
            "register_multimodal_adapter",
            "resolve_multimodal_adapter",
            "list_multimodal_adapters",
        ):
            self.assertIn(name, vjet.__all__)
            self.assertTrue(hasattr(vjet, name))

    def test_runtime_protocols_and_capabilities_to_dict(self) -> None:
        emb = _StubEmbedder()
        rr = _StubReranker()
        mm = _StubMultimodal()
        self.assertIsInstance(emb, BaseEmbedder)
        self.assertIsInstance(rr, BaseReranker)
        self.assertIsInstance(mm, BaseMultimodalEncoder)
        d = mm.capabilities.to_dict()
        self.assertTrue(d["multimodal"])
        self.assertTrue(d["task_lora"])
        self.assertEqual(d["supported_tasks"], ["retrieval", "code"])

    def test_multimodal_adapter_registry(self) -> None:
        self.assertIn("jina-v4", list_multimodal_adapters())
        resolved = resolve_multimodal_adapter("jinaai/jina-embeddings-v4")
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.name, "jina-v4")
        self.assertTrue(resolved.supports_task_lora)

        custom = MultimodalAdapter(
            name="demo-siglip",
            model_patterns=("demo-siglip",),
            supports_task_lora=False,
            supports_multi_vector=False,
            supports_matryoshka=False,
        )
        register_multimodal_adapter("demo-siglip", custom)
        try:
            self.assertEqual(resolve_multimodal_adapter("/models/demo-siglip-base"), custom)
        finally:
            from vjet.interfaces import _MULTIMODAL_ADAPTERS

            _MULTIMODAL_ADAPTERS.pop("demo-siglip", None)

    def test_resolve_output_dimension(self) -> None:
        self.assertIsNone(resolve_output_dimension(None, None))
        self.assertEqual(resolve_output_dimension(512, None), 512)
        self.assertEqual(resolve_output_dimension(None, 256), 256)
        self.assertEqual(resolve_output_dimension(512, 512), 512)
        with self.assertRaises(ValueError):
            resolve_output_dimension(512, 256)
        with self.assertRaises(ValueError):
            resolve_output_dimension(0, None)
        with self.assertRaises(ValueError):
            resolve_output_dimension(True, None)


if __name__ == "__main__":
    unittest.main()
