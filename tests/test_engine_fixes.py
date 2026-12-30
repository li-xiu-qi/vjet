"""Unit tests for EmbeddingEngine batching, dimension, sparse and concurrency fixes."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
    from transformers import AutoConfig, AutoModel

    from vjet.engine import EmbeddingEngine  # noqa: E402

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _FakeTokenizer:
    """Deterministic tokenizer with configurable special ids and text->ids table."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 5]
        self.padding_side = "right"
        self.table: dict[str, list[int]] = {}
        self.batch_calls: list[list[str]] = []

    def _encode_one(self, text: str, max_length: int | None) -> list[int]:
        if text in self.table:
            ids = list(self.table[text])
        else:
            ids = [1] + [6 + (ord(ch) % 100) for ch in text] + [2]
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def __call__(
        self,
        texts,
        padding=False,
        truncation=True,
        max_length=None,
        return_attention_mask=True,
        return_tensors=None,
        **kwargs,
    ):
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        self.batch_calls.append(texts)
        eff_max = max_length if truncation else None
        rows = [self._encode_one(t, eff_max) for t in texts]
        if return_tensors == "pt" or padding:
            width = max((len(r) for r in rows), default=0)
            input_ids = torch.zeros((len(rows), width), dtype=torch.long)
            attn = torch.zeros((len(rows), width), dtype=torch.long)
            for i, r in enumerate(rows):
                input_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
                attn[i, : len(r)] = 1
            return {"input_ids": input_ids, "attention_mask": attn}
        out = {"input_ids": rows}
        if return_attention_mask:
            out["attention_mask"] = [[1] * len(r) for r in rows]
        return out


def _token_hidden(t: int, hidden_size: int) -> torch.Tensor:
    return torch.tensor(
        [float(((t + 1) * (k + 1)) % 23 - 11) for k in range(hidden_size)],
        dtype=torch.float32,
    )


class _PackedPatch:
    """Context manager patching the registered adapter's forward_pack and kernel install."""

    def __init__(self) -> None:
        self.hidden_size = 32
        self.calls: list[dict] = []
        self.in_use = 0
        self.max_in_use = 0
        self.state_lock = threading.Lock()
        self.fail_next = False
        self.sleep = 0.0
        self.install_calls = 0
        self._saved: dict[str, object] = {}

    def __enter__(self):
        from vjet.backends import _PACKED_ADAPTERS, resolve_packed_adapter

        import sys
        import types

        # qwen3 内核模块顶层依赖 triton，CPU 无 triton 环境下用 sys.modules 桩替代
        stub_mod = types.ModuleType("vjet.kernels.qwen3")
        stub_mod.install = self.install
        self._prev_qwen3_mod = sys.modules.get("vjet.kernels.qwen3")
        sys.modules["vjet.kernels.qwen3"] = stub_mod

        # Ensure built-in adapters are loaded and override their forward_pack on all entries.
        import vjet.varlen  # noqa: F401

        for name, adapter in list(_PACKED_ADAPTERS.items()):
            self._saved[name] = adapter
            _PACKED_ADAPTERS[name] = dataclasses.replace(
                adapter,
                forward_pack=self._make_forward(name),
                install_kernels=self._make_install_adapter(adapter.install_kernels),
            )
        return self

    def __exit__(self, *exc):
        from vjet.backends import _PACKED_ADAPTERS

        _PACKED_ADAPTERS.update(self._saved)
        import sys

        if self._prev_qwen3_mod is None:
            sys.modules.pop("vjet.kernels.qwen3", None)
        else:
            sys.modules["vjet.kernels.qwen3"] = self._prev_qwen3_mod

    def _make_install_adapter(self, orig_install):
        if orig_install is None:
            return None

        def _wrapped(model, *, use_fused_norm=True, use_fused_swiglu=True):
            return self.install(model, norm=use_fused_norm, swiglu=use_fused_swiglu)

        return _wrapped

    def install(self, model, *, norm=True, swiglu=False):
        self.install_calls += 1
        with self.state_lock:
            self.in_use += 1
            self.max_in_use = max(self.max_in_use, self.in_use)

        def restore():
            with self.state_lock:
                self.in_use -= 1

        return restore

    def _make_forward(self, adapter_name: str):
        def _forward(model, tokenizer, id_lists, *, use_fused_rotary=True, max_tokens=8192):
            if max_tokens < 1:
                raise ValueError("max_tokens must be >= 1")
            for ids in id_lists:
                if len(ids) == 0 or len(ids) > max_tokens:
                    raise ValueError("each sequence length must satisfy 1 <= len(ids) <= max_tokens")
            self.calls.append(
                {
                    "lengths": [len(ids) for ids in id_lists],
                    "ids": [list(ids) for ids in id_lists],
                    "max_tokens": max_tokens,
                    "model_kind": adapter_name,
                    "use_fused_rotary": use_fused_rotary,
                }
            )
            if self.sleep:
                time.sleep(self.sleep)
            total = sum(len(ids) for ids in id_lists)
            h = torch.zeros((total, self.hidden_size), dtype=torch.float32)
            pos = 0
            for ids in id_lists:
                for t in ids:
                    h[pos] = _token_hidden(int(t), self.hidden_size)
                    pos += 1
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("injected forward failure")
            return h

        return _forward


@unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
class EngineFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_root = Path(self._tmp.name)
        self.cfg = AutoConfig.for_model(
            "qwen3",
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            vocab_size=128,
            max_position_embeddings=512,
        )
        self.tokenizer = _FakeTokenizer(vocab_size=128)

    def _make_model_dir(
        self,
        name: str = "qwen-local",
        *,
        with_sparse: bool = True,
        with_colbert: bool = True,
        colbert_dim: int = 12,
    ) -> Path:
        d = self.tmp_root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(self.cfg.to_dict()), encoding="utf-8")
        (d / "config_sentence_transformers.json").write_text(
            json.dumps({"prompts": {"query": "Q: ", "document": "D: "}}), encoding="utf-8"
        )
        if with_sparse:
            torch.save(
                {"weight": torch.ones(1, 32) * 0.01, "bias": torch.zeros(1)},
                d / "sparse_linear.pt",
            )
        if with_colbert:
            torch.save({"weight": torch.randn(colbert_dim, 32) * 0.05}, d / "colbert_linear.pt")
        return d

    def _make_engine(self, model_dir: Path, **kwargs) -> EmbeddingEngine:
        def make_model(*args, **kw):
            return AutoModel.from_config(self.cfg)

        with mock.patch(
            "vjet.engine.AutoModel.from_pretrained", side_effect=make_model
        ), mock.patch(
            "vjet.engine.AutoTokenizer.from_pretrained", return_value=self.tokenizer
        ):
            return EmbeddingEngine(
                str(model_dir),
                device="cpu",
                dtype="float32",
                use_fused_norm=False,
                max_length=128,
                **kwargs,
            )

    def test_local_sparse_head_auto_loaded(self) -> None:
        model_dir = self._make_model_dir(with_sparse=True)
        eng = self._make_engine(model_dir)
        self.assertFalse(eng.profile.supports_sparse)
        self.assertIsNotNone(eng.sparse_linear)
        self.assertEqual(eng.sparse_linear.in_features, 32)

        plain_dir = self._make_model_dir("no-sparse", with_sparse=False, with_colbert=False)
        eng_plain = self._make_engine(plain_dir)
        self.assertIsNone(eng_plain.sparse_linear)
        with self.assertRaises(ValueError):
            eng_plain.encode_sparse(["hello"])

    def test_sparse_rows_special_ids_amax_and_fallback(self) -> None:
        model_dir = self._make_model_dir(with_sparse=True, with_colbert=False)
        eng = self._make_engine(model_dir)
        with torch.no_grad():
            eng.sparse_linear.weight.zero_()
            eng.sparse_linear.weight[0, 0] = 1.0
            eng.sparse_linear.bias.zero_()

        hidden = torch.zeros(2, 4, 32)
        hidden[0, :, 0] = torch.tensor([4.0, 1.5, 2.5, 3.0])
        hidden[1, :, 0] = torch.tensor([0.75, 8.0, 6.0, -2.0])
        input_ids = torch.tensor([[5, 7, 7, 9], [9, 5, 1, 7]])

        rows = eng._sparse_rows(hidden, input_ids)
        self.assertEqual(rows, [{7: 2.5, 9: 3.0}, {9: 0.75}])
        for row in rows:
            for k, v in row.items():
                self.assertIs(type(k), int)
                self.assertIs(type(v), float)

        # Fallback to cls/eos/pad/unk when all_special_ids is empty: id 5 no longer special.
        self.tokenizer.all_special_ids = []
        rows_fb = eng._sparse_rows(hidden, input_ids)
        self.assertIn(5, rows_fb[1])
        self.assertNotIn(1, rows_fb[1])
        self.tokenizer.all_special_ids = [0, 1, 2, 5]

    def test_encode_sparse_padded_row_isolation(self) -> None:
        model_dir = self._make_model_dir(with_sparse=True, with_colbert=False)
        eng = self._make_engine(model_dir)
        # Pad id 0 intentionally omitted from all_special_ids to exercise mask handling too.
        self.tokenizer.all_special_ids = [1, 2, 5]
        doc = eng.profile.document_prefix
        self.tokenizer.table = {
            f"{doc}a": [1, 11, 5, 11, 2],
            f"{doc}bb": [1, 22, 22, 2],
            f"{doc}ccc": [1, 33, 5, 2],
        }
        with torch.no_grad():
            eng.sparse_linear.weight.zero_()
            eng.sparse_linear.bias.fill_(1.0)
        out = eng.encode_sparse(["a", "bb", "ccc"], batch_size=3)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], {11: 1.0})
        self.assertEqual(out[1], {22: 1.0})
        self.assertEqual(out[2], {33: 1.0})
        for row in out:
            self.assertNotIn(5, row)
            self.assertNotIn(0, row)

    def test_packed_budget_and_row_limits(self) -> None:
        model_dir = self._make_model_dir(with_sparse=False, with_colbert=False)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True
        self.tokenizer.table = {
            "s0": [1, 10, 2],  # len 3
            "s1": [1, 11, 12, 2],  # len 4
            "s2": [1, 13, 2],  # len 3
            "s3": [1, 14, 15, 16, 2],  # len 5
            "s4": [1, 17, 2],  # len 3
        }
        with _PackedPatch() as p:
            out = eng.encode_hybrid(
                ["s0", "s1", "s2", "s3", "s4"],
                dense=True,
                prompt="",
                use_packed=True,
                max_tokens=10,
                batch_size=2,
                normalize=False,
            )
        self.assertIsNotNone(out["dense"])
        self.assertEqual(len(out["dense"]), 5)
        for call in p.calls:
            self.assertLessEqual(len(call["lengths"]), 2)
            if all(n <= 10 for n in call["lengths"]):
                self.assertLessEqual(sum(call["lengths"]), 10)
            self.assertEqual(call["max_tokens"], 10)
            self.assertEqual(call["model_kind"], "qwen3")

        # Row limit alone splits packs of equal short sequences.
        with _PackedPatch() as p2:
            eng.encode_hybrid(
                ["s0", "s2", "s4", "s0"],
                prompt="",
                max_tokens=100,
                batch_size=2,
                normalize=False,
            )
        self.assertEqual([c["lengths"] for c in p2.calls], [[3, 3], [3, 3]])

    def test_packed_overlong_singleton_and_small_max_tokens(self) -> None:
        model_dir = self._make_model_dir(with_sparse=False, with_colbert=False)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True
        long_ids = [1] + list(range(10, 30)) + [2]  # len 22
        self.tokenizer.table = {"long": long_ids, "a": [1, 5, 2], "b": [1, 6, 2, 7]}
        with _PackedPatch() as p:
            out = eng.encode_hybrid(
                ["a", "long", "b"],
                dense=True,
                prompt="",
                max_tokens=8,
                batch_size=8,
                normalize=False,
                output_dimension=4,
            )
        self.assertEqual(len(out["dense"]), 3)
        for vec in out["dense"]:
            self.assertEqual(len(vec), 4)
        singleton_calls = [c for c in p.calls if 22 in c["lengths"]]
        self.assertEqual(len(singleton_calls), 1)
        self.assertEqual(singleton_calls[0]["lengths"], [22])
        self.assertGreaterEqual(singleton_calls[0]["max_tokens"], 22)
        self.assertEqual(singleton_calls[0]["max_tokens"], max(8, 22))

        # Expected last-token pooling per original position (last id of each sequence).
        for i, seq in enumerate([[1, 5, 2], long_ids, [1, 6, 2, 7]]):
            last_t = seq[-1]
            expected = _token_hidden(last_t, 32)[:4].tolist()
            for got, exp in zip(out["dense"][i], expected):
                self.assertAlmostEqual(got, exp, places=5)

        with _PackedPatch():
            out2 = eng.encode_hybrid(
                ["a", "b"],
                prompt="",
                use_packed=True,
                max_tokens=2,
                normalize=False,
            )["dense"]
        self.assertEqual(len(out2), 2)

    def test_sort_packs_restores_order_for_all_heads(self) -> None:
        model_dir = self._make_model_dir(with_sparse=True, with_colbert=True, colbert_dim=12)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True
        self.tokenizer.table = {
            "t0": [1, 10, 2],  # len 3
            "t1": [1, 11, 12, 13, 14, 2],  # len 6
            "t2": [1, 15, 2],  # len 3
            "t3": [1, 16, 17, 18, 2],  # len 5
            "t4": [1, 19, 20, 2],  # len 4
        }
        texts = ["t0", "t1", "t2", "t3", "t4"]
        with _PackedPatch():
            unsorted = eng.encode_hybrid(
                texts,
                prompt="",
                dense=True,
                sparse=True,
                colbert=True,
                sort_packs=False,
                max_tokens=12,
                batch_size=2,
                output_dimension=8,
                normalize=True,
            )
            sorted_out = eng.encode_hybrid(
                texts,
                prompt="",
                dense=True,
                sparse=True,
                colbert=True,
                sort_packs=True,
                max_tokens=12,
                batch_size=2,
                output_dimension=8,
                normalize=True,
            )
        for a, b in zip(sorted_out["dense"], unsorted["dense"]):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=5)
        for a, b in zip(sorted_out["sparse"], unsorted["sparse"]):
            self.assertEqual(set(a), set(b))
            for k in a:
                self.assertAlmostEqual(a[k], b[k], places=5)
        for ca, cb in zip(sorted_out["colbert"], unsorted["colbert"]):
            self.assertEqual(len(ca), len(cb))
            for ra, rb in zip(ca, cb):
                for x, y in zip(ra, rb):
                    self.assertAlmostEqual(x, y, places=5)

        # Also verify prefix handling (query prefix from local ST config) in packed mode.
        self.tokenizer.batch_calls.clear()
        with _PackedPatch():
            eng.encode_hybrid(
                ["abc", "defgh"], query=True, dense=True, sort_packs=True, normalize=False
            )
        q_prefix = eng.profile.query_prefix
        self.assertTrue(any(f"{q_prefix}abc" in call for call in self.tokenizer.batch_calls))
        self.tokenizer.batch_calls.clear()
        with _PackedPatch():
            eng.encode_hybrid(
                ["abc"], prompt="Custom: ", query=True, dense=True, normalize=False
            )
        self.assertIn(["Custom: abc"], self.tokenizer.batch_calls)

    def test_packed_sparse_semantics_and_missing_heads(self) -> None:
        model_dir = self._make_model_dir(with_sparse=True, with_colbert=True)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True
        self.tokenizer.table = {
            "x": [1, 5, 21, 21, 2],
            "y": [1, 22, 5, 2],
        }
        with torch.no_grad():
            eng.sparse_linear.weight.zero_()
            eng.sparse_linear.bias.fill_(1.5)
        with _PackedPatch():
            out = eng.encode_hybrid(
                ["x", "y"],
                prompt="",
                dense=False,
                sparse=True,
                sort_packs=True,
                use_packed=True,
            )
        self.assertIsNone(out["dense"])
        self.assertIsNone(out["colbert"])
        self.assertEqual(out["sparse"], [{21: 1.5}, {22: 1.5}])

        plain_dir = self._make_model_dir("plain", with_sparse=False, with_colbert=False)
        eng_plain = self._make_engine(plain_dir)
        eng_plain._supports_packed = lambda: True
        with self.assertRaises(ValueError):
            eng_plain.encode_hybrid(["a"], dense=False, sparse=True, use_packed=False)
        with self.assertRaises(ValueError):
            eng_plain._encode_packed_core(["a"], sparse=True)
        with self.assertRaises(ValueError):
            eng_plain._encode_packed_core(["a"], colbert=True)
        with self.assertRaises(ValueError):
            eng_plain.encode_hybrid(["a"], dense=True, colbert=True)

    def test_output_dimension_strict_validation(self) -> None:
        model_dir = self._make_model_dir(with_sparse=True, with_colbert=True, colbert_dim=12)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True

        with _PackedPatch():
            self._check_output_dimension_cases(eng)

    def _check_output_dimension_cases(self, eng: EmbeddingEngine) -> None:
        for bad in (0, -2, True, False, 33, 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    eng.encode(["hello"], use_packed=False, output_dimension=bad)
                with self.assertRaises(ValueError):
                    eng.encode(["hello"], use_packed=True, output_dimension=bad)

        # Non-packed encode_hybrid rules.
        for bad in (0, -2, True):
            with self.assertRaises(ValueError):
                eng.encode_hybrid(["hello"], use_packed=False, output_dimension=bad)
            with self.assertRaises(ValueError):
                eng.encode_hybrid(
                    ["hello"], dense=False, colbert=True, use_packed=False, output_dimension=bad
                )

        # colbert-only max_dim = colbert out_features (12)
        for use_packed in (False, True):
            with self.assertRaises(ValueError):
                eng.encode_hybrid(
                    ["hello"],
                    dense=False,
                    colbert=True,
                    use_packed=use_packed,
                    output_dimension=13,
                )
            out_c = eng.encode_hybrid(
                ["hello"],
                dense=False,
                colbert=True,
                use_packed=use_packed,
                output_dimension=12,
                normalize=False,
            )
            self.assertEqual(len(out_c["colbert"][0][0]), 12)
            self.assertIsNone(out_c["dense"])

        # dense + colbert max_dim = min(32, 12) = 12
        for use_packed in (False, True):
            with self.assertRaises(ValueError):
                eng.encode_hybrid(
                    ["hello"],
                    dense=True,
                    colbert=True,
                    use_packed=use_packed,
                    output_dimension=20,
                )
            ok = eng.encode_hybrid(
                ["hello"],
                dense=True,
                colbert=True,
                use_packed=use_packed,
                output_dimension=12,
                normalize=False,
            )
            self.assertEqual(len(ok["dense"][0]), 12)
            self.assertEqual(len(ok["colbert"][0][0]), 12)

        # Validation precedes empty-items return and budget checks in _encode_packed_core.
        for bad in (0, True, -1, 33):
            with self.assertRaises(ValueError):
                eng._encode_packed_core([], output_dimension=bad)
            with self.assertRaises(ValueError):
                eng._encode_packed_core([], dense=False, colbert=True, output_dimension=13)
        for kwargs in ({"batch_size": 0}, {"batch_size": -1}, {"max_tokens": 0}, {"max_tokens": -2}):
            with self.assertRaises(ValueError):
                eng._encode_packed_core([], **kwargs)
        empty_ok = eng._encode_packed_core([], output_dimension=8)
        self.assertEqual(empty_ok, {"dense": [], "sparse": None, "colbert": None})

        self.assertEqual(eng.encode([], use_packed=False), [])
        self.assertEqual(eng.encode([], use_packed=True), [])

    def test_padded_encode_prefix_output_dim_and_normalize(self) -> None:
        model_dir = self._make_model_dir(with_sparse=False, with_colbert=False)
        eng = self._make_engine(model_dir)
        out_q = eng.encode(["abc"], query=True, use_packed=False, output_dimension=8, normalize=True)
        out_prompt = eng.encode(
            ["abc"], prompt="Q: ", use_packed=False, output_dimension=8, normalize=True
        )
        out_doc = eng.encode(["abc"], use_packed=False, output_dimension=8, normalize=True)
        self.assertEqual(len(out_q[0]), 8)
        for a, b in zip(out_q, out_prompt):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=5)
        diff = max(abs(a - b) for a, b in zip(out_q[0], out_doc[0]))
        self.assertGreater(diff, 1e-4)
        norm = sum(v * v for v in out_q[0]) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_kernel_restored_on_exception_and_flags(self) -> None:
        model_dir = self._make_model_dir(with_sparse=False, with_colbert=False)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True
        self.tokenizer.table = {"a": [1, 10, 2], "b": [1, 11, 12, 2]}
        with _PackedPatch() as p:
            p.fail_next = True
            with self.assertRaises(RuntimeError):
                eng.encode_hybrid(
                    ["a", "b"], use_fused_norm=True, use_fused_swiglu=False
                )
            self.assertEqual(p.in_use, 0)
            self.assertEqual(p.install_calls, 1)

            # Subsequent normal request works and restores kernels.
            eng.encode_hybrid(["a", "b"], use_fused_norm=False, use_fused_swiglu=True)
            self.assertEqual(p.in_use, 0)
            self.assertEqual(p.install_calls, 2)

            # Neither flag enabled -> install is not called.
            eng.encode_hybrid(["a"], use_fused_norm=False, use_fused_swiglu=False)
            self.assertEqual(p.install_calls, 2)
            self.assertEqual(p.in_use, 0)

    def test_concurrent_packed_kernel_scope_serialized(self) -> None:
        model_dir = self._make_model_dir(with_sparse=False, with_colbert=False)
        eng = self._make_engine(model_dir)
        eng._supports_packed = lambda: True
        self.assertTrue(hasattr(eng, "_infer_lock"))
        errors: list[BaseException] = []

        with _PackedPatch() as p:
            p.sleep = 0.01

            def worker(i: int) -> None:
                try:
                    res = eng.encode_hybrid(
                        [f"item-{i}", f"other-{i}-text"],
                        use_fused_norm=True,
                        use_fused_swiglu=True,
                    )
                    if len(res["dense"]) != 2:
                        errors.append(AssertionError("unexpected dense batch length"))
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(p.max_in_use, 1)
        self.assertEqual(p.in_use, 0)


@unittest.skipUnless(HAS_TORCH, "torch is required")
class ContextManagerAndHintTests(unittest.TestCase):
    def test_engines_support_context_manager_close(self):
        from vjet.rerank import CrossEncoderReranker

        for cls in (EmbeddingEngine, CrossEncoderReranker):
            inst = cls.__new__(cls)
            calls: list[int] = []
            inst.close = lambda: calls.append(1)  # type: ignore[method-assign]
            with inst as entered:
                self.assertIs(entered, inst)
            self.assertEqual(calls, [1])

    def test_offline_cache_miss_message_hints_local_files_only(self):
        with mock.patch(
            "vjet.engine.AutoTokenizer.from_pretrained",
            side_effect=OSError("local cache miss"),
        ):
            with self.assertRaises(OSError) as ctx:
                EmbeddingEngine("org/not-cached-model", device="cpu", local_files_only=True)
        self.assertIn("local_files_only=False", str(ctx.exception))
        self.assertIn("local cache miss", str(ctx.exception))

    def test_cpu_only_cuda_default_message_mentions_cpu_option(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA is available on this machine")
        with self.assertRaises(ValueError) as ctx:
            EmbeddingEngine("org/not-cached-model", device="cuda")
        self.assertIn("device='cpu'", str(ctx.exception))


@unittest.skipUnless(HAS_TORCH, "torch is required")
class PackedPoolOnlyPruningTests(unittest.TestCase):
    def test_qwen_causal_pool_only_matches_full_and_prunes_final_mlp(self):
        import types
        import torch.nn as nn
        import vjet.varlen as varlen

        torch.manual_seed(7)
        hidden, heads, head_dim = 16, 2, 8
        mlp_rows: list[int] = []

        class _Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(hidden))

            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w

        class _MLP(nn.Module):
            def __init__(self, track: bool = False):
                super().__init__()
                self.fc1 = nn.Linear(hidden, hidden * 2, bias=False)
                self.fc2 = nn.Linear(hidden * 2, hidden, bias=False)
                self.track = track

            def forward(self, x):
                if self.track:
                    mlp_rows.append(x.shape[0])
                return self.fc2(torch.nn.functional.silu(self.fc1(x)))

        class _Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.k_proj = nn.Linear(hidden, hidden, bias=False)
                self.v_proj = nn.Linear(hidden, hidden, bias=False)
                self.o_proj = nn.Linear(hidden, hidden, bias=False)

        class _Layer(nn.Module):
            def __init__(self, track: bool = False):
                super().__init__()
                self.input_layernorm = _Norm()
                self.self_attn = _Attn()
                self.post_attention_layernorm = _Norm()
                self.mlp = _MLP(track=track)

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(
                    num_attention_heads=heads,
                    num_key_value_heads=heads,
                    hidden_size=hidden,
                    head_dim=head_dim,
                )
                self.embed_tokens = nn.Embedding(64, hidden)
                self.layers = nn.ModuleList([_Layer(False), _Layer(True)])
                self.norm = _Norm()

            def rotary_emb(self, x, position_ids):
                total = position_ids.numel()
                return torch.ones(1, total, head_dim), torch.zeros(1, total, head_dim)

        model = _Model().eval()
        id_lists = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10]]

        def _fake_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
            lens = (cu_q[1:] - cu_q[:-1]).tolist()
            return varlen._sdpa_fallback(q, k, v, lens, causal=True)

        with mock.patch.object(varlen, "varlen_attn", side_effect=_fake_varlen):
            with torch.inference_mode():
                full = varlen._forward_one_pack_qwen_causal(
                    model, None, id_lists, use_fused_rotary=False, has_qk_norm=False, pool_only=False
                )
                pruned = varlen._forward_one_pack_qwen_causal(
                    model, None, id_lists, use_fused_rotary=False, has_qk_norm=False, pool_only=True
                )

        last_idx = torch.tensor([2, 7, 9], dtype=torch.long)
        self.assertEqual(pruned.shape, (3, hidden))
        self.assertLess((full[last_idx] - pruned).abs().max().item(), 1e-5)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(full[last_idx], pruned, dim=-1).min().item(),
            0.999999,
        )
        self.assertEqual(mlp_rows, [10, 3])

    def test_xlmr_pool_only_matches_full_and_prunes_final_ffn(self):
        import types
        import torch.nn as nn
        import vjet.varlen as varlen

        torch.manual_seed(11)
        hidden, heads = 16, 2
        ffn_rows: list[int] = []

        class _SelfAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.query = nn.Linear(hidden, hidden)
                self.key = nn.Linear(hidden, hidden)
                self.value = nn.Linear(hidden, hidden)

        class _AttnOut(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = nn.Linear(hidden, hidden)

            def forward(self, h, res):
                return self.dense(h) + res

        class _Inter(nn.Module):
            def __init__(self, track: bool = False):
                super().__init__()
                self.dense = nn.Linear(hidden, hidden * 2)
                self.track = track

            def forward(self, x):
                if self.track:
                    ffn_rows.append(x.shape[0])
                return torch.nn.functional.gelu(self.dense(x))

        class _LayerOut(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = nn.Linear(hidden * 2, hidden)

            def forward(self, h, res):
                return self.dense(h) + res

        class _Layer(nn.Module):
            def __init__(self, track: bool = False):
                super().__init__()
                self.attention = types.SimpleNamespace(self=_SelfAttn(), output=_AttnOut())
                self.intermediate = _Inter(track=track)
                self.output = _LayerOut()

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(num_attention_heads=heads, hidden_size=hidden)
                self.emb = nn.Embedding(64, hidden)
                self.layers = nn.ModuleList([_Layer(False), _Layer(True)])
                self.encoder = types.SimpleNamespace(layer=self.layers)

            def embeddings(self, input_ids, position_ids, token_type_ids):
                return (self.emb(input_ids),)

        model = _Model().eval()
        id_lists = [[0, 2, 3, 4], [0, 5, 6], [0, 7, 8, 9, 10]]

        def _fake_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
            lens = (cu_q[1:] - cu_q[:-1]).tolist()
            return varlen._sdpa_fallback(q, k, v, lens, causal=False)

        with mock.patch.object(varlen, "varlen_attn", side_effect=_fake_varlen):
            with torch.inference_mode():
                full = varlen._forward_one_pack_xlmr(model, None, id_lists, pool_only=False)
                pruned = varlen._forward_one_pack_xlmr(model, None, id_lists, pool_only=True)

        cls_idx = torch.tensor([0, 4, 7], dtype=torch.long)
        self.assertEqual(pruned.shape, (3, hidden))
        self.assertLess((full[cls_idx] - pruned).abs().max().item(), 1e-5)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(full[cls_idx], pruned, dim=-1).min().item(),
            0.999999,
        )
        self.assertEqual(ffn_rows, [12, 3])


if __name__ == "__main__":
    unittest.main()
