"""CPU-only offline unit tests for CrossEncoderReranker and SentenceEncoder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import math
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch

    from vjet.rerank import CrossEncoderReranker
    from vjet import st_compat
    from vjet.st_compat import SentenceEncoder

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _FakeTokenizer:
    """Deterministic tokenizer mapping each document string to a fixed token id."""

    def __init__(self, doc_values=None):
        self.padding_side = "left"
        self._doc_values = dict(doc_values or {})
        self._next_id = 100

    def _token_for(self, doc):
        if doc not in self._doc_values:
            self._doc_values[doc] = self._next_id
            self._next_id += 1
        return self._doc_values[doc]

    def __call__(self, queries, documents, **kwargs):
        batch = len(documents)
        ids = torch.tensor([[self._token_for(d)] for d in documents], dtype=torch.long)
        return {
            "input_ids": ids,
            "attention_mask": torch.ones((batch, 1), dtype=torch.long),
        }


class _FakeModel:
    """Fake sequence-classification model with concurrency tracking."""

    def __init__(self, num_labels=1, score_fn=None, constant=None, sleep_s=0.0):
        self.num_labels = num_labels
        self._score_fn = score_fn
        self._constant = constant
        self._sleep_s = sleep_s
        self._active = 0
        self.max_active = 0
        self.forward_calls = 0
        self._lock = threading.Lock()

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        with self._lock:
            self._active += 1
            self.forward_calls += 1
            if self._active > self.max_active:
                self.max_active = self._active
        try:
            if self._sleep_s:
                time.sleep(self._sleep_s)
            ids = inputs["input_ids"]
            batch = ids.shape[0]
            if self._constant is not None:
                base = torch.full((batch,), float(self._constant), dtype=torch.float32)
            else:
                base = ids[:, 0].to(dtype=torch.float32)
                if self._score_fn is not None:
                    base = torch.tensor(
                        [self._score_fn(int(v)) for v in ids[:, 0].tolist()],
                        dtype=torch.float32,
                    )
            logits = base.unsqueeze(-1).repeat(1, self.num_labels)
            return SimpleNamespace(logits=logits)
        finally:
            with self._lock:
                self._active -= 1


@unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
class CrossEncoderRerankerTests(unittest.TestCase):
    def _make_reranker(self, model=None, tokenizer=None, **kwargs):
        tokenizer = tokenizer if tokenizer is not None else _FakeTokenizer()
        model = model if model is not None else _FakeModel(num_labels=1)
        kwargs.setdefault("device", "cpu")
        with mock.patch(
            "vjet.rerank.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ) as tok_cls, mock.patch(
            "vjet.rerank.AutoModelForSequenceClassification.from_pretrained",
            return_value=model,
        ) as model_cls:
            reranker = CrossEncoderReranker("fake-reranker", **kwargs)
        reranker._mock_tok_cls = tok_cls
        reranker._mock_model_cls = model_cls
        return reranker

    def test_local_files_only_defaults_to_true(self):
        reranker = self._make_reranker()
        tok_kwargs = reranker._mock_tok_cls.call_args.kwargs
        model_kwargs = reranker._mock_model_cls.call_args.kwargs
        self.assertIs(tok_kwargs.get("local_files_only"), True)
        self.assertIs(model_kwargs.get("local_files_only"), True)

        reranker_explicit = self._make_reranker(local_files_only=False)
        self.assertIs(
            reranker_explicit._mock_tok_cls.call_args.kwargs.get("local_files_only"),
            False,
        )
        self.assertIs(
            reranker_explicit._mock_model_cls.call_args.kwargs.get("local_files_only"),
            False,
        )

    def test_valid_dtype_strings_pass_torch_dtype_to_model(self):
        for name, expected in (
            ("float16", torch.float16),
            ("bfloat16", torch.bfloat16),
            ("float32", torch.float32),
        ):
            with self.subTest(dtype=name):
                reranker = self._make_reranker(dtype=name)
                self.assertEqual(
                    reranker._mock_model_cls.call_args.kwargs.get("dtype"), expected
                )
        reranker_obj = self._make_reranker(dtype=torch.bfloat16)
        self.assertEqual(
            reranker_obj._mock_model_cls.call_args.kwargs.get("dtype"),
            torch.bfloat16,
        )

    def test_invalid_dtype_string_raises_value_error_before_from_pretrained(self):
        for bad in ("not_a_dtype_xyz", "float64", "int8", "fp16", ""):
            with self.subTest(dtype=bad):
                with mock.patch(
                    "vjet.rerank.AutoTokenizer.from_pretrained"
                ) as tok_cls, mock.patch(
                    "vjet.rerank.AutoModelForSequenceClassification.from_pretrained"
                ) as model_cls:
                    with self.assertRaises(ValueError):
                        CrossEncoderReranker("fake-reranker", device="cpu", dtype=bad)
                    self.assertEqual(tok_cls.call_count, 0)
                    self.assertEqual(model_cls.call_count, 0)

    def test_num_labels_two_rejected_by_score_and_rank(self):
        reranker = self._make_reranker(model=_FakeModel(num_labels=2))
        with self.assertRaises(ValueError):
            reranker.score("query", ["doc a", "doc b"])
        with self.assertRaises(ValueError):
            reranker.rank("query", ["doc a", "doc b"])

    def test_num_labels_one_scores_match_documents_and_batching(self):
        # Use distinct token ids mapped to deterministic scores via score_fn.
        tokenizer = _FakeTokenizer({"d0": 10, "d1": 20, "d2": 30, "d3": 40, "d4": 50})
        score_map = {10: 0.5, 20: -1.25, 30: 3.75, 40: 0.0, 50: 2.5}
        model = _FakeModel(
            num_labels=1, score_fn=lambda token_id: score_map[token_id]
        )
        reranker = self._make_reranker(model=model, tokenizer=tokenizer)
        docs = ["d0", "d1", "d2", "d3", "d4"]
        scores = reranker.score("query", docs, batch_size=2)
        self.assertEqual(len(scores), len(docs))
        self.assertTrue(all(isinstance(s, float) for s in scores))
        for got, doc in zip(scores, docs):
            self.assertAlmostEqual(got, score_map[tokenizer._doc_values[doc]])
        self.assertEqual(model.forward_calls, 3)
        self.assertEqual(reranker.score("query", []), [])
        self.assertEqual(reranker.rank("query", []), [])

    def test_rank_tie_stability_top_k_and_sorting(self):
        tokenizer = _FakeTokenizer({"a": 1, "b": 2, "c": 3, "d": 4, "e": 5})
        table = {1: 2.0, 2: 5.0, 3: 5.0, 4: 5.0, 5: 1.0}
        reranker = self._make_reranker(
            model=_FakeModel(num_labels=1, score_fn=lambda i: table[i]),
            tokenizer=tokenizer,
        )
        docs = ["a", "b", "c", "d", "e"]
        top3 = reranker.rank("query", docs, top_k=3)
        self.assertEqual([item["index"] for item in top3], [1, 2, 3])
        self.assertEqual([item["score"] for item in top3], [5.0, 5.0, 5.0])
        self.assertTrue(all(set(item) == {"index", "score"} for item in top3))

        full = reranker.rank("query", docs)
        self.assertEqual([item["index"] for item in full], [1, 2, 3, 0, 4])
        self.assertEqual(reranker.rank("query", docs, top_k=0), [])
        self.assertEqual(len(reranker.rank("query", docs, top_k=99)), len(docs))

        # Constant-score model: ties must preserve ascending original indices.
        const_reranker = self._make_reranker(
            model=_FakeModel(num_labels=1, constant=0.75)
        )
        const_top3 = const_reranker.rank("query", ["x", "y", "z", "w"], top_k=3)
        self.assertEqual([item["index"] for item in const_top3], [0, 1, 2])
        self.assertEqual([item["score"] for item in const_top3], [0.75, 0.75, 0.75])

    def test_invalid_top_k_batch_size_query_documents_raise_value_error(self):
        reranker = self._make_reranker()
        for bad_top_k in (-1, True, False, 1.5, "2"):
            with self.subTest(top_k=bad_top_k):
                with self.assertRaises(ValueError):
                    reranker.rank("query", ["doc"], top_k=bad_top_k)
        for bad_bs in (0, -1, True, False, 1.5, "4"):
            with self.subTest(batch_size=bad_bs):
                with self.assertRaises(ValueError):
                    reranker.score("query", ["doc"], batch_size=bad_bs)
                with self.assertRaises(ValueError):
                    reranker.rank("query", ["doc"], batch_size=bad_bs)
        for bad_query in ("", None, 123, ["q"]):
            with self.subTest(query=bad_query):
                with self.assertRaises(ValueError):
                    reranker.score(bad_query, ["doc"])
        for bad_docs in ("abc", "doc", None, 123, {"a", "b"}, ["ok", 123], [None]):
            with self.subTest(documents=bad_docs):
                with self.assertRaises(ValueError):
                    reranker.score("query", bad_docs)
                with self.assertRaises(ValueError):
                    reranker.rank("query", bad_docs)

    def test_non_finite_logits_raise_runtime_error(self):
        reranker = self._make_reranker(
            model=_FakeModel(num_labels=1, score_fn=lambda i: float("nan"))
        )
        with self.assertRaises(RuntimeError):
            reranker.score("query", ["doc"])

    def test_concurrent_score_serializes_model_forward(self):
        model = _FakeModel(num_labels=1, sleep_s=0.03)
        reranker = self._make_reranker(model=model)
        num_threads = 6
        barrier = threading.Barrier(num_threads)
        results = [None] * num_threads
        errors = []

        def worker(idx):
            try:
                barrier.wait(timeout=5)
                results[idx] = reranker.score("query", ["a", "b", "c"], batch_size=3)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(model.max_active, 1)
        for res in results:
            self.assertIsNotNone(res)
            self.assertEqual(len(res), 3)
            self.assertTrue(all(isinstance(v, float) for v in res))

    def test_close_releases_model_reference(self):
        reranker = self._make_reranker()
        reranker.close()
        self.assertIsNone(reranker.model)


class _FakeEmbeddingEngine:
    """Fake EmbeddingEngine recording encode kwargs and returning list rows."""

    def __init__(self, model, device="cuda", max_length=None, local_files_only=True, **kwargs):
        self.model = model
        self.device = device
        self.max_length = 384 if max_length is None else max_length
        self.local_files_only = local_files_only
        self.extra_kwargs = dict(kwargs)
        self.calls = []
        self.closed = False

    def encode(
        self,
        sentences,
        *,
        prompt=None,
        batch_size=None,
        normalize=None,
        output_dimension=None,
    ):
        self.calls.append(
            {
                "sentences": sentences,
                "prompt": prompt,
                "batch_size": batch_size,
                "normalize": normalize,
                "output_dimension": output_dimension,
            }
        )
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        rows = []
        for item in items:
            dim = output_dimension if output_dimension is not None else 4
            rows.append([float(len(item) + j + 1) for j in range(dim)])
        if normalize:
            normed = []
            for row in rows:
                n = math.sqrt(sum(v * v for v in row)) or 1.0
                normed.append([v / n for v in row])
            rows = normed
        return rows

    def close(self):
        self.closed = True


@unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
class SentenceEncoderTests(unittest.TestCase):
    def _make_encoder(self, **kwargs):
        fake_engine = _FakeEmbeddingEngine("ignored")
        with mock.patch.object(
            st_compat, "EmbeddingEngine", return_value=fake_engine
        ) as cls_mock:
            enc = SentenceEncoder("fake-model", **kwargs)
        return enc, fake_engine, cls_mock

    def test_default_and_explicit_none_pass_normalize_false(self):
        enc, engine, cls_mock = self._make_encoder()
        self.assertIs(engine.local_files_only, True)
        self.assertEqual(enc.max_seq_length, engine.max_length)

        out = enc.encode("hello")
        self.assertEqual(len(engine.calls), 1)
        self.assertIs(engine.calls[-1]["normalize"], False)
        self.assertIsNot(engine.calls[-1]["normalize"], None)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (4,))
        np.testing.assert_allclose(out, np.array([6.0, 7.0, 8.0, 9.0], dtype=np.float32))

        enc.encode("hello", normalize_embeddings=None)
        self.assertIs(engine.calls[-1]["normalize"], False)
        self.assertIsNot(engine.calls[-1]["normalize"], None)

    def test_normalize_true_passes_true_and_normalizes_output(self):
        enc, engine, _ = self._make_encoder()
        out = enc.encode("hello", normalize_embeddings=True)
        self.assertIs(engine.calls[-1]["normalize"], True)
        self.assertIsInstance(out, np.ndarray)
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0, places=5)

    def test_encode_shapes_types_and_convert_to_numpy_false(self):
        enc, engine, _ = self._make_encoder()

        single_list = enc.encode("abcd", convert_to_numpy=False)
        self.assertIsInstance(single_list, list)
        self.assertTrue(all(isinstance(v, float) for v in single_list))
        self.assertEqual(single_list, [5.0, 6.0, 7.0, 8.0])
        self.assertIs(engine.calls[-1]["normalize"], False)

        multi_np = enc.encode(["a", "bb", "ccc"])
        self.assertIsInstance(multi_np, np.ndarray)
        self.assertEqual(multi_np.dtype, np.float32)
        self.assertEqual(multi_np.shape, (3, 4))
        self.assertIs(engine.calls[-1]["normalize"], False)

        multi_list = enc.encode(["a", "bb"], convert_to_numpy=False)
        self.assertIsInstance(multi_list, list)
        self.assertEqual(len(multi_list), 2)
        for row in multi_list:
            self.assertIsInstance(row, list)
            self.assertTrue(all(isinstance(v, float) for v in row))
        self.assertEqual(multi_list[1], [3.0, 4.0, 5.0, 6.0])

        empty_np = enc.encode([])
        self.assertIsInstance(empty_np, np.ndarray)
        self.assertEqual(empty_np.shape, (0, 0))
        self.assertEqual(empty_np.dtype, np.float32)

        empty_list = enc.encode([], convert_to_numpy=False)
        self.assertIsInstance(empty_list, list)
        self.assertEqual(empty_list, [])

    def test_similarity_cosine_matrix_1d_and_2d(self):
        enc, _, _ = self._make_encoder()
        a = [1.0, 0.0]
        sim_self = enc.similarity(a, a)
        self.assertIsInstance(sim_self, np.ndarray)
        self.assertEqual(sim_self.dtype, np.float32)
        self.assertEqual(sim_self.shape, (1, 1))
        np.testing.assert_allclose(sim_self, np.array([[1.0]], dtype=np.float32), atol=1e-6)

        arr_a = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        arr_b = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        sim = enc.similarity(arr_a, arr_b)
        self.assertEqual(sim.shape, (2, 2))
        expected = np.array(
            [[1.0, 1.0 / math.sqrt(2.0)], [0.0, 1.0 / math.sqrt(2.0)]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(sim, expected, atol=1e-5)
        self.assertEqual(enc.similarity([1.0, 0.0], [0.0, 1.0]).shape, (1, 1))

    def test_close_delegates_to_engine(self):
        enc, engine, _ = self._make_encoder()
        self.assertFalse(engine.closed)
        enc.close()
        self.assertTrue(engine.closed)


@unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
class CausalRerankerTests(unittest.TestCase):
    """Lock the Qwen3-Reranker template contract: system=instruction, query/document roles."""

    def test_causal_yes_no_uses_query_and_document_roles(self):
        class FakeTok:
            pad_token_id = 0
            eos_token = "<eos>"
            padding_side = "right"
            truncation_side = "right"

            def convert_tokens_to_ids(self, token):
                return {"no": 10, "yes": 11}[token]

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                roles = {m["role"]: m["content"] for m in messages}
                return f"{roles.get('query', '')}|{roles.get('document', '')}"

            def __call__(self, prompts, padding=True, truncation=True, max_length=512,
                         add_special_tokens=False, return_tensors="pt"):
                lens = [len(s) for s in prompts]
                width = max(lens)
                ids = [[1] * l + [0] * (width - l) for l in lens]
                mask = [[1] * l + [0] * (width - l) for l in lens]
                return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

        class FakeCausalModel:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, input_ids=None, attention_mask=None):
                # 文档包含 "capital" 时提高 yes logit，其余提高 no logit
                batch, seq = input_ids.shape
                logits = torch.zeros((batch, seq, 20))
                for b in range(batch):
                    pos = int(attention_mask[b].sum().item()) - 1
                    logits[b, pos, 11 if b == 0 else 10] = 6.0
                return SimpleNamespace(logits=logits)

        with mock.patch("vjet.rerank.AutoTokenizer.from_pretrained", return_value=FakeTok()), \
             mock.patch("vjet.rerank.AutoModelForCausalLM.from_pretrained", return_value=FakeCausalModel()), \
             mock.patch("vjet.rerank.os.path.isfile", return_value=True), \
             mock.patch("builtins.open", mock.mock_open(read_data='{"architectures": ["Qwen3ForCausalLM"]}')):
            rr = CrossEncoderReranker("fake/qwen3-reranker", device="cpu")
            prompts = rr._build_causal_prompts("capital?", ["Paris", "Beijing"], "retrieve facts")
            assert prompts == ["capital?|Paris", "capital?|Beijing"], prompts
            scores = rr.score("capital?", ["Beijing is capital", "Cake recipe"], batch_size=2)
            assert all(0.0 <= s <= 1.0 for s in scores), scores
            assert scores[0] > scores[1], scores


if __name__ == "__main__":
    unittest.main()
