"""Tests for vjet.profiles against real model fixture directories."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vjet.profiles import load_local_profile, profile_from_config

FIX = Path(os.environ.get("EE_FIXTURES_DIR", str(Path(__file__).resolve().parents[1] / "fixtures")))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class RealFixtureProfilesTests(unittest.TestCase):
    """Concrete field-value assertions on profiles loaded from real fixtures."""

    def test_bge_m3_local_defaults(self) -> None:
        profile = load_local_profile(str(FIX / "bge-m3"))
        self.assertEqual(profile.family, "bge-m3")
        self.assertEqual(profile.pooling, "cls")
        self.assertIs(profile.normalize, True)
        self.assertIs(profile.supports_sparse, True)
        self.assertEqual(profile.model_type, "xlm-roberta")
        self.assertEqual(profile.max_length, 1024)
        self.assertIs(profile.causal, False)
        self.assertEqual(profile.dtype, "float16")
        self.assertEqual(profile.query_prefix, "")
        self.assertEqual(profile.document_prefix, "")
        self.assertIsNone(profile.adapter)
        self.assertEqual(profile.name, str(FIX / "bge-m3"))

    def test_bge_m3_local_max_length_override(self) -> None:
        profile = load_local_profile(str(FIX / "bge-m3"), max_length=512)
        self.assertEqual(profile.max_length, 512)
        self.assertEqual(profile.family, "bge-m3")
        self.assertEqual(profile.pooling, "cls")
        self.assertIs(profile.supports_sparse, True)
        self.assertIs(profile.normalize, True)

    def test_qwen3_local_profile_and_prompt_from_st_config(self) -> None:
        st_config = _read_json(FIX / "qwen3-0.6b" / "config_sentence_transformers.json")
        expected_query = st_config["prompts"]["query"]

        profile = load_local_profile(str(FIX / "qwen3-0.6b"))
        self.assertEqual(profile.family, "qwen3")
        self.assertEqual(profile.pooling, "last")
        self.assertIs(profile.causal, True)
        self.assertEqual(profile.document_prefix, "")
        self.assertEqual(profile.query_prefix, expected_query)
        self.assertIsInstance(profile.query_prefix, str)
        self.assertNotEqual(profile.query_prefix, "")
        self.assertGreater(len(profile.query_prefix), 10)
        self.assertEqual(
            profile.query_prefix,
            "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:",
        )
        self.assertEqual(profile.model_type, "qwen3")
        self.assertIs(profile.supports_sparse, False)
        self.assertIs(profile.normalize, True)
        self.assertEqual(profile.dtype, "float16")
        self.assertEqual(profile.max_length, 1024)
        self.assertIsNone(profile.adapter)

    def test_bge_base_zh_missing_pooling_falls_back_to_cls(self) -> None:
        self.assertFalse((FIX / "bge-base-zh" / "1_Pooling" / "config.json").is_file())
        profile = load_local_profile(str(FIX / "bge-base-zh"))
        self.assertEqual(profile.pooling, "cls")
        self.assertIs(profile.normalize, True)
        self.assertIs(profile.supports_sparse, False)
        self.assertEqual(profile.model_type, "bert")
        self.assertEqual(profile.family, "bge")
        self.assertIs(profile.causal, False)
        self.assertEqual(profile.query_prefix, "")
        self.assertEqual(profile.document_prefix, "")

    def test_bge_small_zh_missing_pooling_falls_back_to_cls(self) -> None:
        self.assertFalse((FIX / "bge-small-zh" / "1_Pooling" / "config.json").is_file())
        profile = load_local_profile(str(FIX / "bge-small-zh"))
        self.assertEqual(profile.pooling, "cls")
        self.assertIs(profile.normalize, True)
        self.assertIs(profile.supports_sparse, False)
        self.assertEqual(profile.model_type, "bert")
        self.assertEqual(profile.family, "bge")
        self.assertIs(profile.causal, False)
        self.assertEqual(profile.query_prefix, "")
        self.assertEqual(profile.document_prefix, "")

    def test_profile_from_config_bert_explicit_pooling_priority(self) -> None:
        config = {
            "model_type": "bert",
            "_name_or_path": "BAAI/bge-base-zh-v1.5",
        }
        mean_profile = profile_from_config(
            config,
            model_name="BAAI/bge-base-zh-v1.5",
            pooling_config={
                "pooling_mode_mean_tokens": True,
                "pooling_mode_cls_token": False,
            },
        )
        self.assertEqual(mean_profile.pooling, "mean")
        self.assertEqual(mean_profile.family, "bge")

        cls_profile = profile_from_config(
            config,
            model_name="BAAI/bge-base-zh-v1.5",
            pooling_config={"pooling_mode_cls_token": True},
        )
        self.assertEqual(cls_profile.pooling, "cls")

        none_pooling_profile = profile_from_config(
            config,
            model_name="BAAI/bge-base-zh-v1.5",
            pooling_config=None,
        )
        self.assertEqual(none_pooling_profile.pooling, "mean")

        both_true_profile = profile_from_config(
            config,
            model_name="BAAI/bge-base-zh-v1.5",
            pooling_config={
                "pooling_mode_mean_tokens": True,
                "pooling_mode_cls_token": True,
            },
        )
        self.assertEqual(both_true_profile.pooling, "mean")

    def test_profile_from_config_bert_default_pooling_rules(self) -> None:
        non_bge = profile_from_config(
            {"model_type": "bert", "_name_or_path": "bert-base-uncased"},
            pooling_config=None,
        )
        self.assertEqual(non_bge.family, "generic")
        self.assertEqual(non_bge.pooling, "mean")

        bge_empty_pooling_cfg = profile_from_config(
            {"model_type": "bert"},
            model_name="BAAI/bge-base-zh-v1.5",
            pooling_config={},
        )
        self.assertEqual(bge_empty_pooling_cfg.family, "bge")
        self.assertEqual(bge_empty_pooling_cfg.pooling, "mean")

        explicit_cls_non_bge = profile_from_config(
            {"model_type": "bert"},
            model_name="bert-base-uncased",
            pooling_config={"pooling_mode_cls_token": True},
        )
        self.assertEqual(explicit_cls_non_bge.pooling, "cls")
        self.assertEqual(explicit_cls_non_bge.family, "generic")

    def test_profile_from_config_xlm_roberta_pooling_rules(self) -> None:
        bge_m3 = profile_from_config(
            {"model_type": "xlm-roberta", "_name_or_path": "BAAI/bge-m3"},
            pooling_config={"pooling_mode_mean_tokens": True},
        )
        self.assertEqual(bge_m3.family, "bge-m3")
        self.assertEqual(bge_m3.pooling, "cls")
        self.assertIs(bge_m3.supports_sparse, True)

        other_xlmr = profile_from_config(
            {"model_type": "xlm-roberta", "_name_or_path": "intfloat/multilingual-e5"},
            pooling_config={
                "pooling_mode_mean_tokens": True,
                "pooling_mode_cls_token": False,
            },
        )
        self.assertEqual(other_xlmr.family, "generic")
        self.assertEqual(other_xlmr.pooling, "mean")
        self.assertIs(other_xlmr.supports_sparse, False)

    def test_jina_v5_small_local_profile(self) -> None:
        st_config = _read_json(FIX / "jina-v5-small" / "config_sentence_transformers.json")
        profile = load_local_profile(str(FIX / "jina-v5-small"))
        self.assertEqual(profile.pooling, "last")
        self.assertIs(profile.supports_sparse, False)
        self.assertEqual(profile.query_prefix, "Query: ")
        self.assertEqual(profile.document_prefix, "Document: ")
        self.assertEqual(profile.query_prefix, st_config["prompts"]["query"])
        self.assertEqual(profile.document_prefix, st_config["prompts"]["document"])
        self.assertEqual(profile.family, "jina-v5-small")
        self.assertIs(profile.causal, True)
        self.assertIs(profile.normalize, True)
        self.assertEqual(profile.dtype, "bfloat16")
        self.assertEqual(profile.adapter, "retrieval")
        self.assertEqual(profile.model_type, "jina_embeddings_v5")
        self.assertEqual(profile.max_length, 1024)

    def test_jina_v5_nano_local_profile(self) -> None:
        st_config = _read_json(FIX / "jina-v5-nano" / "config_sentence_transformers.json")
        profile = load_local_profile(str(FIX / "jina-v5-nano"))
        self.assertEqual(profile.pooling, "last")
        self.assertIs(profile.supports_sparse, False)
        self.assertEqual(profile.query_prefix, "Query: ")
        self.assertEqual(profile.document_prefix, "Document: ")
        self.assertEqual(profile.query_prefix, st_config["prompts"]["query"])
        self.assertEqual(profile.document_prefix, st_config["prompts"]["document"])
        self.assertEqual(profile.family, "jina-v5-nano")
        self.assertIs(profile.causal, False)
        self.assertIs(profile.normalize, True)
        self.assertEqual(profile.dtype, "bfloat16")
        self.assertEqual(profile.adapter, "retrieval")
        self.assertEqual(profile.model_type, "jina_embeddings_v5")
        self.assertEqual(profile.max_length, 1024)

    def test_profile_from_config_prompt_fallbacks_and_custom_prompts(self) -> None:
        jina_default = profile_from_config(
            {"model_type": "jina_embeddings_v5", "hidden_size": 768}, st_config=None
        )
        self.assertEqual(jina_default.query_prefix, "Query: ")
        self.assertEqual(jina_default.document_prefix, "Document: ")

        jina_custom = profile_from_config(
            {"model_type": "jina_embeddings_v5", "hidden_size": 1024},
            st_config={"prompts": {"query": "Q>", "document": "D>"}},
        )
        self.assertEqual(jina_custom.query_prefix, "Q>")
        self.assertEqual(jina_custom.document_prefix, "D>")
        self.assertEqual(jina_custom.family, "jina-v5-small")
        self.assertIs(jina_custom.causal, True)

        qwen_default = profile_from_config({"model_type": "qwen3"}, st_config={})
        self.assertEqual(
            qwen_default.query_prefix,
            "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:",
        )
        self.assertEqual(qwen_default.document_prefix, "")

    def test_profile_from_config_name_and_dtype_resolution(self) -> None:
        explicit_name = profile_from_config(
            {"model_type": "bert", "_name_or_path": "BAAI/bge-base-zh-v1.5"},
            model_name="custom-dir-name",
        )
        self.assertEqual(explicit_name.name, "custom-dir-name")
        self.assertEqual(explicit_name.family, "bge")
        self.assertEqual(explicit_name.dtype, "float16")

        fallback_name = profile_from_config(
            {"model_type": "bert", "_name_or_path": "BAAI/bge-base-zh-v1.5"},
            model_name="",
        )
        self.assertEqual(fallback_name.name, "BAAI/bge-base-zh-v1.5")
        self.assertEqual(fallback_name.dtype, "float16")

    def test_load_local_profile_dtype_and_max_length_overrides(self) -> None:
        profile = load_local_profile(
            str(FIX / "jina-v5-small"), max_length=256, dtype="float32"
        )
        self.assertEqual(profile.dtype, "float32")
        self.assertEqual(profile.max_length, 256)
        self.assertEqual(profile.family, "jina-v5-small")

    def test_max_length_invalid_values_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            load_local_profile(str(FIX / "bge-m3"), max_length=0)
        with self.assertRaises(ValueError):
            load_local_profile(str(FIX / "bge-m3"), max_length=-128)
        with self.assertRaises(ValueError):
            profile_from_config({"model_type": "bert"}, max_length=0)
        with self.assertRaises(ValueError):
            profile_from_config({"model_type": "qwen3"}, max_length=-1)

    def test_max_length_boundaries_and_type_behavior(self) -> None:
        self.assertEqual(
            profile_from_config({"model_type": "bert"}, max_length=None).max_length,
            1024,
        )
        self.assertEqual(
            profile_from_config({"model_type": "bert"}, max_length=1).max_length,
            1,
        )
        with self.assertRaises(TypeError):
            profile_from_config({"model_type": "bert"}, max_length="512")  # type: ignore[arg-type]

    def test_unsupported_model_type_raises_value_error(self) -> None:
        for model_type in ("totally_unknown_arch_xyz", "roberta", "gpt2", None):
            with self.subTest(model_type=model_type):
                with self.assertRaises(ValueError):
                    profile_from_config({"model_type": model_type})
        with self.assertRaises(ValueError):
            profile_from_config({})

    def test_all_six_fixtures_metadata_integrity(self) -> None:
        expected = {
            "bge-m3": ("bge-m3", "xlm-roberta", "cls"),
            "qwen3-0.6b": ("qwen3", "qwen3", "last"),
            "bge-base-zh": ("bge", "bert", "cls"),
            "bge-small-zh": ("bge", "bert", "cls"),
            "jina-v5-small": ("jina-v5-small", "jina_embeddings_v5", "last"),
            "jina-v5-nano": ("jina-v5-nano", "jina_embeddings_v5", "last"),
        }
        self.assertEqual(len(expected), 6)
        for name, (family, model_type, pooling) in expected.items():
            with self.subTest(fixture=name):
                directory = FIX / name
                self.assertTrue((directory / "config.json").is_file())
                profile = load_local_profile(str(directory))
                self.assertIsInstance(profile.max_length, int)
                self.assertGreater(profile.max_length, 0)
                self.assertIsInstance(profile.dtype, str)
                self.assertIn(profile.dtype, {"float16", "bfloat16", "float32"})
                self.assertIsInstance(profile.pooling, str)
                self.assertIn(profile.pooling, {"cls", "mean", "last"})
                self.assertIsInstance(profile.query_prefix, str)
                self.assertIsInstance(profile.document_prefix, str)
                self.assertIsInstance(profile.supports_sparse, bool)
                self.assertIsInstance(profile.causal, bool)
                self.assertIs(profile.normalize, True)
                self.assertEqual(profile.model_type, model_type)
                self.assertEqual(profile.family, family)
                self.assertEqual(profile.pooling, pooling)
                self.assertEqual(profile.name, str(directory))


if __name__ == "__main__":
    unittest.main()
