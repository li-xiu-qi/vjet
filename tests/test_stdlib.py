"""Standard-library tests for profiles, batching, sparse, and HTTP server."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vjet.batching import (  # noqa: E402
    length_sorted_indices,
    restore_order,
    token_budget_batches,
)
from vjet.profiles import (  # noqa: E402
    ModelProfile,
    load_local_profile,
    profile_from_config,
)
from vjet.server import create_server  # noqa: E402
from vjet.sparse import (  # noqa: E402
    aggregate_sparse,
    map_token_ids,
    sparse_dot,
)

_WORKER_ROOT = Path(__file__).resolve().parents[1]


class BatchingTests(unittest.TestCase):
    """Tests for length sorting, budget batching, and order restoration."""

    def test_length_sorted_indices_descending_and_tie_stability(self) -> None:
        self.assertEqual(length_sorted_indices([5, 2, 5, 1, 2]), [0, 2, 1, 4, 3])
        self.assertEqual(
            length_sorted_indices([5, 2, 5, 1, 2], descending=True), [0, 2, 1, 4, 3]
        )

    def test_length_sorted_indices_ascending_and_empty(self) -> None:
        self.assertEqual(
            length_sorted_indices([5, 2, 5, 1, 2], descending=False), [3, 1, 4, 0, 2]
        )
        self.assertEqual(length_sorted_indices([]), [])
        self.assertEqual(length_sorted_indices([], descending=False), [])

    def test_length_sorted_indices_rejects_non_positive_or_non_integer(self) -> None:
        for lengths in ([0], [3, -1], [True, 2], [2.5], ["4"]):
            with self.subTest(lengths=lengths):
                with self.assertRaises(ValueError):
                    length_sorted_indices(lengths)  # type: ignore[arg-type]

    def test_token_budget_batches_respects_token_budget(self) -> None:
        batches = token_budget_batches([4, 3, 2, 5, 1], max_tokens=6, max_size=3)
        self.assertEqual(batches, [[0], [1, 2], [3, 4]])
        for batch in batches:
            self.assertLessEqual(len(batch), 3)

    def test_token_budget_batches_respects_max_size_and_custom_order(self) -> None:
        self.assertEqual(
            token_budget_batches([2, 2, 2, 2, 2], max_tokens=100, max_size=2),
            [[0, 1], [2, 3], [4]],
        )
        self.assertEqual(
            token_budget_batches(
                [5, 1, 4, 2], max_tokens=5, max_size=10, order=[1, 3, 2, 0]
            ),
            [[1, 3], [2], [0]],
        )
        self.assertEqual(token_budget_batches([], max_tokens=4, max_size=2), [])

    def test_token_budget_batches_sorted_order_round_trip(self) -> None:
        lengths = [7, 3, 9, 3, 5]
        order = length_sorted_indices(lengths, descending=False)
        batches = token_budget_batches(
            lengths, max_tokens=12, max_size=3, order=order
        )
        flat = [index for batch in batches for index in batch]
        self.assertEqual(sorted(flat), [0, 1, 2, 3, 4])
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            self.assertLessEqual(sum(lengths[i] for i in batch), 12)
        restored = restore_order([lengths[i] for i in flat], flat)
        self.assertEqual(restored, lengths)

    def test_token_budget_batches_invalid_budgets_and_lengths(self) -> None:
        bad_calls = (
            ([2, 3], 0, 2),
            ([2, 3], -1, 2),
            ([2, 3], True, 2),
            ([2, 3], 5, 0),
            ([2, 3], 5, -2),
            ([2, 3], 5, False),
            ([6, 2], 5, 2),
        )
        for lengths, max_tokens, max_size in bad_calls:
            with self.subTest(lengths=lengths, max_tokens=max_tokens, max_size=max_size):
                with self.assertRaises(ValueError):
                    token_budget_batches(lengths, max_tokens, max_size)
        with self.assertRaises(ValueError):
            token_budget_batches([0, 2], max_tokens=5, max_size=2)

    def test_token_budget_batches_invalid_order_permutations(self) -> None:
        for order in ([0, 0, 1], [0, 1, 3], [0, 1], [0, -1, 2], [0, True, 2], [0.0, 1, 2]):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    token_budget_batches(
                        [2, 3, 4], max_tokens=10, max_size=3, order=order  # type: ignore[arg-type]
                    )

    def test_restore_order_inverts_permutation_and_validates(self) -> None:
        self.assertEqual(
            restore_order(["first", "second", "third"], [2, 0, 1]),
            ["second", "third", "first"],
        )
        self.assertEqual(restore_order([], []), [])

        bad_indices = (
            [0, 1],
            [0, 1, 1],
            [0, 2, 3],
            [0, -1, 2],
            [0, True, 2],
            [0, 1.0, 2],
        )
        for indices in bad_indices:
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    restore_order(["a", "b", "c"], indices)  # type: ignore[arg-type]


class SparseTests(unittest.TestCase):
    """Tests for sparse aggregation, vocabulary mapping, and dot products."""

    def test_aggregate_sparse_max_skips_unused_and_non_positive_and_sorts(self) -> None:
        result = aggregate_sparse(
            [[5, 1, 5, 3, 4, 1], [2, 7]],
            [[0.5, 1.2, 0.9, -3.0, 0.0, 2.5], [0.4, -0.1]],
            unused_ids={4, 7},
        )
        self.assertEqual(result, [{1: 2.5, 5: 0.9}, {2: 0.4}])
        self.assertEqual(list(result[0].keys()), [1, 5])
        self.assertEqual(list(result[1].keys()), [2])

    def test_aggregate_sparse_empty_rows_and_input_immutability(self) -> None:
        token_ids = [[3, 3], []]
        weights = [[1.0, 2.0], []]
        result = aggregate_sparse(token_ids, weights)
        self.assertEqual(result, [{3: 2.0}, {}])
        self.assertEqual(token_ids, [[3, 3], []])
        self.assertEqual(weights, [[1.0, 2.0], []])

    def test_aggregate_sparse_length_mismatch_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_sparse([[1, 2]], [[0.5]])
        with self.assertRaises(ValueError):
            aggregate_sparse([[1], [2, 3]], [[0.5], [0.2]])
        with self.assertRaises(ValueError):
            aggregate_sparse([[1]], [[0.5], [0.2]])

    def test_aggregate_sparse_nan_weight_raises_value_error(self) -> None:
        nan = float("nan")
        with self.assertRaises(ValueError):
            aggregate_sparse([[1, 2]], [[0.5, nan]])
        # NaN is rejected even if its token id would otherwise be filtered out.
        with self.assertRaises(ValueError):
            aggregate_sparse([[9]], [[nan]], unused_ids={9})

    def test_map_token_ids_skips_unknown_and_non_positive_weights(self) -> None:
        mapped = map_token_ids(
            [{3: 0.5, 1: 0.75, 2: -0.2, 8: 0.9}, {42: 1.0, 2: 0.0}, {}],
            {1: "alpha", 2: "beta", 3: "gamma"},
        )
        self.assertEqual(mapped, [{"alpha": 0.75, "gamma": 0.5}, {}, {}])
        self.assertEqual(list(mapped[0].keys()), ["alpha", "gamma"])

    def test_sparse_dot_disjoint_overlapping_and_empty(self) -> None:
        self.assertEqual(sparse_dot({1: 2.0, 2: 3.0}, {3: 4.0, 5: 1.0}), 0.0)
        self.assertAlmostEqual(
            sparse_dot({1: 2.0, 2: 3.0, 4: 1.5}, {1: -1.0, 2: 4.0, 3: 10.0}), 10.0
        )
        self.assertEqual(sparse_dot({}, {1: 2.0}), 0.0)
        self.assertEqual(sparse_dot({}, {}), 0.0)


class ProfilesTests(unittest.TestCase):
    """Tests for profile inference and local JSON config loading."""

    def _make_model_dir(self, name: str, files: dict[str, dict[str, Any]]) -> Path:
        temp = tempfile.TemporaryDirectory(dir=_WORKER_ROOT)
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / name
        for relative_path, payload in files.items():
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload), encoding="utf-8")
        root.mkdir(parents=True, exist_ok=True)
        return root

    def test_model_profile_defaults(self) -> None:
        profile = ModelProfile(
            name="demo", family="generic", model_type="bert", pooling="mean"
        )
        self.assertEqual(profile.max_length, 1024)
        self.assertEqual(profile.dtype, "float16")
        self.assertTrue(profile.normalize)
        self.assertFalse(profile.supports_sparse)
        self.assertFalse(profile.causal)

    def test_profile_from_config_bge_m3(self) -> None:
        profile = profile_from_config(
            {"model_type": "xlm-roberta", "_name_or_path": "BAAI/bge-m3"},
            model_name="BAAI/BGE-M3",
        )
        self.assertEqual(profile.family, "bge-m3")
        self.assertTrue(profile.supports_sparse)
        self.assertEqual(profile.pooling, "cls")
        self.assertFalse(profile.causal)
        self.assertEqual(profile.model_type, "xlm-roberta")
        self.assertEqual(profile.max_length, 1024)

    def test_profile_from_config_xlm_roberta_mean_pooling_metadata(self) -> None:
        profile = profile_from_config(
            {"model_type": "xlm-roberta", "_name_or_path": "intfloat/multilingual-e5"},
            pooling_config={"pooling_mode_mean_tokens": True, "pooling_mode_cls_token": False},
            max_length=256,
            dtype="float32",
        )
        self.assertEqual(profile.name, "intfloat/multilingual-e5")
        self.assertEqual(profile.family, "generic")
        self.assertEqual(profile.pooling, "mean")
        self.assertFalse(profile.supports_sparse)
        self.assertEqual(profile.max_length, 256)
        self.assertEqual(profile.dtype, "float32")

    def test_profile_from_config_bert_variants(self) -> None:
        bge = profile_from_config({"model_type": "bert"}, model_name="BAAI/bge-base-en-v1.5")
        self.assertEqual(bge.family, "bge")
        self.assertEqual(bge.pooling, "mean")

        cls_bert = profile_from_config(
            {"model_type": "bert"},
            model_name="bert-base-uncased",
            pooling_config={"pooling_mode_cls_token": True},
        )
        self.assertEqual(cls_bert.family, "generic")
        self.assertEqual(cls_bert.pooling, "cls")

    def test_profile_from_config_qwen3_causal_last_and_prompts(self) -> None:
        default_prompt = profile_from_config({"model_type": "qwen3"})
        self.assertEqual(default_prompt.family, "qwen3")
        self.assertEqual(default_prompt.pooling, "last")
        self.assertTrue(default_prompt.causal)
        self.assertNotEqual(default_prompt.query_prefix, "")
        self.assertEqual(default_prompt.document_prefix, "")

        gemma = profile_from_config(
            {"model_type": "gemma3_text", "_name_or_path": "google/embeddinggemma-300m"},
            pooling_config={"pooling_mode_mean_tokens": True},
        )
        self.assertEqual(gemma.family, "embeddinggemma")
        self.assertEqual(gemma.pooling, "mean")
        self.assertEqual(gemma.dtype, "bfloat16")
        self.assertIn("query:", gemma.query_prefix)

        q2 = profile_from_config({"model_type": "qwen2", "_name_or_path": "BAAI/bge-code-v1"})
        self.assertEqual(q2.family, "qwen2")
        self.assertEqual(q2.pooling, "last")
        self.assertTrue(q2.causal)

        jv3 = profile_from_config(
            {
                "model_type": None,
                "architectures": ["XLMRobertaModel"],
                "auto_map": {"AutoModel": "jinaai/xlm-roberta-flash-implementation--modeling_lora.XLMRobertaLoRA"},
            },
            model_name="jina-v3",
        )
        self.assertEqual(jv3.family, "jina-v3")
        self.assertEqual(jv3.pooling, "mean")
        self.assertTrue(jv3.trust_remote_code)

        mb = profile_from_config(
            {"model_type": "modernbert", "_name_or_path": "Alibaba-NLP/gte-modernbert-base"},
            pooling_config={"pooling_mode_cls_token": True},
        )
        self.assertEqual(mb.family, "modernbert")
        self.assertEqual(mb.pooling, "cls")

        nomic = profile_from_config({"model_type": "nomic_bert", "_name_or_path": "nomic-ai/nomic-embed-text-v1.5"})
        self.assertEqual(nomic.family, "nomic")
        self.assertEqual(nomic.pooling, "mean")
        self.assertEqual(nomic.query_prefix, "search_query: ")

        # Generic 1_Pooling fallback for unknown model_type
        custom_enc = profile_from_config(
            {"model_type": "my_custom_encoder"},
            pooling_config={"pooling_mode_mean_tokens": True},
        )
        self.assertEqual(custom_enc.family, "generic")
        self.assertEqual(custom_enc.pooling, "mean")

        from vjet.backends import (
            _PACKED_ADAPTERS,
            PackedAdapter,
            register_packed_adapter,
            resolve_onnx_providers,
            resolve_packed_adapter,
        )
        saved_q2 = _PACKED_ADAPTERS.get("qwen2")
        try:
            dummy = PackedAdapter(name="qwen2", pooling_position="last", forward_pack=lambda *a, **k: None)
            register_packed_adapter("qwen2", dummy)
            self.assertIs(resolve_packed_adapter(q2), dummy)
        finally:
            if saved_q2 is None:
                _PACKED_ADAPTERS.pop("qwen2", None)
            else:
                _PACKED_ADAPTERS["qwen2"] = saved_q2

        self.assertEqual(resolve_onnx_providers("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]), ["CPUExecutionProvider"])
        self.assertEqual(resolve_onnx_providers("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"]), ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(resolve_onnx_providers("dml", ["DmlExecutionProvider", "CPUExecutionProvider"]), ["DmlExecutionProvider", "CPUExecutionProvider"])

        custom = profile_from_config(
            {"model_type": "qwen3"},
            st_config={"prompts": {"query": "Q: ", "document": "D: "}},
            dtype="bfloat16",
        )
        self.assertTrue(custom.causal)
        self.assertEqual(custom.pooling, "last")
        self.assertEqual(custom.query_prefix, "Q: ")
        self.assertEqual(custom.document_prefix, "D: ")
        self.assertEqual(custom.dtype, "bfloat16")

    def test_profile_from_config_invalid_inputs_raise_value_error(self) -> None:
        for model_type in ("roberta", "gpt2", None):
            with self.subTest(model_type=model_type):
                with self.assertRaises(ValueError):
                    profile_from_config({"model_type": model_type})
        for max_length in (0, -128):
            with self.subTest(max_length=max_length):
                with self.assertRaises(ValueError):
                    profile_from_config(
                        {"model_type": "bert"}, max_length=max_length
                    )

    def test_load_local_profile_bge_m3_from_config_files(self) -> None:
        directory = self._make_model_dir(
            "bge-m3-local",
            {
                "config.json": {"model_type": "xlm-roberta"},
                "1_Pooling/config.json": {
                    "pooling_mode_cls_token": False,
                    "pooling_mode_mean_tokens": True,
                },
            },
        )
        profile = load_local_profile(str(directory), max_length=512, dtype="float32")
        self.assertEqual(profile.family, "bge-m3")
        self.assertTrue(profile.supports_sparse)
        self.assertEqual(profile.pooling, "cls")
        self.assertEqual(profile.max_length, 512)
        self.assertEqual(profile.dtype, "float32")

    def test_load_local_profile_bert_and_qwen3_optional_files(self) -> None:
        bert_dir = self._make_model_dir(
            "bert-local",
            {
                "config.json": {"model_type": "bert"},
                "1_Pooling/config.json": {"pooling_mode_mean_tokens": True},
            },
        )
        bert = load_local_profile(bert_dir)  # type: ignore[arg-type]
        self.assertEqual(bert.family, "generic")
        self.assertEqual(bert.pooling, "mean")
        self.assertEqual(bert.name, str(bert_dir))

        qwen_dir = self._make_model_dir(
            "qwen-local",
            {
                "config.json": {"model_type": "qwen3"},
                "config_sentence_transformers.json": {
                    "prompts": {"query": "Find: ", "document": "Passage: "}
                },
            },
        )
        qwen = load_local_profile(str(qwen_dir))
        self.assertTrue(qwen.causal)
        self.assertEqual(qwen.pooling, "last")
        self.assertEqual(qwen.query_prefix, "Find: ")
        self.assertEqual(qwen.document_prefix, "Passage: ")

    def test_load_local_profile_invalid_max_length_raises_value_error(self) -> None:
        directory = self._make_model_dir(
            "bert-invalid-length", {"config.json": {"model_type": "bert"}}
        )
        with self.assertRaises(ValueError):
            load_local_profile(str(directory), max_length=0)


class _FakeEngine:
    """Small deterministic engine returning plain Python lists."""

    def __init__(self) -> None:
        self.calls: list[tuple[str | list[str], bool]] = []

    def encode(
        self, input_value: str | list[str], query: bool = False
    ) -> list[float] | list[list[float]]:
        self.calls.append((input_value, query))
        if isinstance(input_value, str):
            return [0.25, 0.5, 0.75]
        return [[0.1 * (row + 1), 0.2 * (row + 1), 0.3] for row, _ in enumerate(input_value)]

    def count_tokens(self, input_value: str | list[str]) -> int:
        if isinstance(input_value, str):
            return len(input_value.split())
        return sum(len(item.split()) for item in input_value)


@contextmanager
def _running_server(engine: _FakeEngine, default_model: str = "test-model") -> Iterator[str]:
    """Run a local server on an ephemeral port and always clean it up."""
    server = create_server(
        engine, host="127.0.0.1", port=0, default_model=default_model
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request_json(
    url: str, method: str = "GET", body: bytes | None = None
) -> tuple[int, dict[str, Any]]:
    """Send an HTTP request and return status code with decoded JSON body."""
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = urllib.request.Request(
        url, data=body, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            raw = exc.read()
        finally:
            exc.close()
    decoded = json.loads(raw.decode("utf-8"))
    return status, decoded


class ServerTests(unittest.TestCase):
    """End-to-end HTTP tests for the embedding server."""

    def test_health_and_models_endpoints(self) -> None:
        with _running_server(_FakeEngine(), default_model="my-embedder") as base_url:
            status, health = _request_json(f"{base_url}/health")
            self.assertEqual(status, 200)
            self.assertEqual(health, {"status": "ok"})

            status, models = _request_json(f"{base_url}/v1/models")
            self.assertEqual(status, 200)
            self.assertEqual(models["object"], "list")
            self.assertEqual(len(models["data"]), 1)
            self.assertEqual(models["data"][0]["id"], "my-embedder")
            self.assertEqual(models["data"][0]["object"], "model")

    def test_embeddings_single_string_shape_and_query_flag(self) -> None:
        engine = _FakeEngine()
        with _running_server(engine, default_model="default-model") as base_url:
            body = json.dumps(
                {"input": "hello world", "model": "explicit-model", "query": True}
            ).encode("utf-8")
            status, payload = _request_json(
                f"{base_url}/v1/embeddings", method="POST", body=body
            )
            self.assertEqual(status, 200)
            self.assertEqual(payload["object"], "list")
            self.assertEqual(payload["model"], "explicit-model")
            self.assertEqual(len(payload["data"]), 1)
            self.assertEqual(payload["data"][0]["object"], "embedding")
            self.assertEqual(payload["data"][0]["index"], 0)
            self.assertEqual(payload["data"][0]["embedding"], [0.25, 0.5, 0.75])
            self.assertEqual(payload["usage"], {"prompt_tokens": 2, "total_tokens": 2})
            self.assertEqual(engine.calls, [("hello world", True)])

    def test_embeddings_list_of_strings_shape_and_default_model(self) -> None:
        engine = _FakeEngine()
        with _running_server(engine, default_model="default-model") as base_url:
            body = json.dumps({"input": ["alpha beta", "gamma"]}).encode("utf-8")
            status, payload = _request_json(
                f"{base_url}/v1/embeddings", method="POST", body=body
            )
            self.assertEqual(status, 200)
            self.assertEqual(payload["model"], "default-model")
            self.assertEqual(len(payload["data"]), 2)
            self.assertEqual([item["index"] for item in payload["data"]], [0, 1])
            for item in payload["data"]:
                self.assertEqual(item["object"], "embedding")
                self.assertEqual(len(item["embedding"]), 3)
                self.assertTrue(all(isinstance(v, float) for v in item["embedding"]))
            self.assertEqual(payload["usage"], {"prompt_tokens": 3, "total_tokens": 3})
            self.assertEqual(engine.calls, [(["alpha beta", "gamma"], False)])

    def test_embeddings_invalid_inputs_return_400(self) -> None:
        with _running_server(_FakeEngine()) as base_url:
            bad_payloads = (
                {"input": ""},
                {"input": []},
                {"model": "test-model"},
                {"input": [""]},
                {"input": ["ok", ""]},
                {"input": 123},
                {"input": ["ok", 1]},
            )
            for bad in bad_payloads:
                with self.subTest(payload=bad):
                    body = json.dumps(bad).encode("utf-8")
                    status, payload = _request_json(
                        f"{base_url}/v1/embeddings", method="POST", body=body
                    )
                    self.assertEqual(status, 400)
                    self.assertIn("error", payload)
                    self.assertEqual(
                        payload["error"]["type"], "invalid_request_error"
                    )

            status, payload = _request_json(
                f"{base_url}/v1/embeddings", method="POST", body=b'["not", "an", "object"]'
            )
            self.assertEqual(status, 400)
            self.assertIn("error", payload)

    def test_embeddings_broken_json_returns_400_and_server_stays_up(self) -> None:
        with _running_server(_FakeEngine()) as base_url:
            for broken in (b'{"input": "unterminated', b'{"input":', b'\xff\xfe'):
                with self.subTest(body=broken):
                    status, payload = _request_json(
                        f"{base_url}/v1/embeddings", method="POST", body=broken
                    )
                    self.assertEqual(status, 400)
                    self.assertIn("error", payload)

            status, health = _request_json(f"{base_url}/health")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

    def test_unknown_paths_return_404(self) -> None:
        with _running_server(_FakeEngine()) as base_url:
            status, payload = _request_json(f"{base_url}/does-not-exist")
            self.assertEqual(status, 404)
            self.assertIn("error", payload)

            status, payload = _request_json(
                f"{base_url}/v1/unknown",
                method="POST",
                body=json.dumps({"input": "hi"}).encode("utf-8"),
            )
            self.assertEqual(status, 404)
            self.assertIn("error", payload)


class PublicApiLazyExportTests(unittest.TestCase):
    def test_top_level_client_export_works_without_torch(self):
        import vjet
        from vjet import EmbeddingClient

        self.assertIs(EmbeddingClient, vjet.EmbeddingClient)
        with EmbeddingClient("http://127.0.0.1:9") as client:
            self.assertEqual(client.host, "127.0.0.1")

    def test_missing_torch_lazy_export_error_names_extra(self):
        import importlib
        from unittest import mock

        import vjet

        had = "EmbeddingEngine" in vjet.__dict__
        old = vjet.__dict__.pop("EmbeddingEngine", None)
        self.addCleanup(
            lambda: vjet.__dict__.__setitem__("EmbeddingEngine", old) if had else vjet.__dict__.pop("EmbeddingEngine", None)
        )
        err = ModuleNotFoundError("No module named 'torch'", name="torch")
        with mock.patch.object(importlib, "import_module", side_effect=err):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                _ = vjet.EmbeddingEngine
        self.assertIn('".[torch]"', str(ctx.exception))
        self.assertIn("torch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
