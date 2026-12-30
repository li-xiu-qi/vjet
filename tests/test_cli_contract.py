"""Independent standard-library contract tests for ``vjet.cli``."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vjet.cli import build_parser, main  # noqa: E402

_MISSING = object()


class FakeEngine:
    """In-memory stand-in for ``EmbeddingEngine`` recording every interaction."""

    instances: list[FakeEngine] = []
    errors: dict[str, Exception] = {}
    colbert_linear_value: object | None = None
    sparse_return: object = [{10: 0.5, 42: 0.25}]

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = dict(kwargs)
        self.calls: list[tuple[str, tuple, dict]] = []
        self.close_calls = 0
        self.colbert_linear = type(self).colbert_linear_value
        type(self).instances.append(self)

    @property
    def close_count(self) -> int:
        return self.close_calls

    def _record(self, method_name: str, args: tuple, kwargs: dict) -> None:
        self.calls.append((method_name, args, dict(kwargs)))
        error = type(self).errors.get(method_name)
        if error is not None:
            raise error

    def encode(self, *args, **kwargs):
        self._record("encode", args, kwargs)
        return [[0.125, 0.25, 0.5]]

    def encode_sparse(self, *args, **kwargs):
        self._record("encode_sparse", args, kwargs)
        return type(self).sparse_return

    def encode_colbert(self, *args, **kwargs):
        self._record("encode_colbert", args, kwargs)
        return [[[0.1, 0.2], [0.3, 0.4]]]

    def close(self) -> None:
        self.close_calls += 1
        self.calls.append(("close", (), {}))


class FakeServer:
    """Fake HTTP server stopping ``serve_forever`` via ``KeyboardInterrupt``."""

    def __init__(self) -> None:
        self.serve_forever_calls = 0
        self.server_close_calls = 0
        self.calls: list[tuple[str, tuple, dict]] = []

    def serve_forever(self) -> None:
        self.serve_forever_calls += 1
        self.calls.append(("serve_forever", (), {}))
        raise KeyboardInterrupt()

    def server_close(self) -> None:
        self.server_close_calls += 1
        self.calls.append(("server_close", (), {}))


class FakeTeiServerFactory:
    """Callable fake for ``create_server``."""

    def __init__(self, server: FakeServer) -> None:
        self.server = server
        self.calls: list[tuple[tuple, dict]] = []
        self.error: Exception | None = None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, dict(kwargs)))
        if self.error is not None:
            raise self.error
        return self.server


class FakeReranker:
    instances: list[FakeReranker] = []
    error: Exception | None = None
    rank_error: Exception | None = None

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = dict(kwargs)
        self.close_calls = 0
        self.rank_calls: list[tuple] = []
        type(self).instances.append(self)
        if type(self).error is not None:
            raise type(self).error

    def rank(self, query, documents, *, top_k=None, batch_size=16):
        self.rank_calls.append((query, list(documents), {"top_k": top_k, "batch_size": batch_size}))
        if type(self).rank_error is not None:
            raise type(self).rank_error
        ranked = [{"index": i, "score": float(len(d) - 10)} for i, d in enumerate(documents)]
        ranked.sort(key=lambda item: -item["score"])
        return ranked if top_k is None else ranked[:top_k]

    def close(self) -> None:
        self.close_calls += 1


class FakeMultiModalEncoder:
    instances: list[FakeMultiModalEncoder] = []
    error: Exception | None = None

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = dict(kwargs)
        self.close_calls = 0
        type(self).instances.append(self)
        if type(self).error is not None:
            raise type(self).error

    def close(self) -> None:
        self.close_calls += 1


class CliContractTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep temporary files inside the project workspace and always clean up.
        self._temp_dir = tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1]
        )
        self.addCleanup(self._temp_dir.cleanup)
        self.temp_path = Path(self._temp_dir.name)

        FakeEngine.instances = []
        FakeEngine.errors = {}
        FakeEngine.colbert_linear_value = None
        FakeEngine.sparse_return = [{10: 0.5, 42: 0.25}]
        FakeReranker.instances = []
        FakeReranker.error = None
        FakeReranker.rank_error = None
        FakeMultiModalEncoder.instances = []
        FakeMultiModalEncoder.error = None

        self.fake_server = FakeServer()
        self.tei_factory = FakeTeiServerFactory(self.fake_server)

        modules = {
            "vjet.engine": self._make_module(
                "vjet.engine", "EmbeddingEngine", FakeEngine
            ),
            "vjet.server": self._make_module(
                "vjet.server", "create_server", self.tei_factory
            ),
            "vjet.rerank": self._make_module(
                "vjet.rerank", "CrossEncoderReranker", FakeReranker
            ),
            "vjet.multimodal": self._make_module(
                "vjet.multimodal", "MultiModalEncoder", FakeMultiModalEncoder
            ),
        }

        self._saved_modules = {
            name: sys.modules.get(name, _MISSING) for name in modules
        }
        parent = sys.modules.get("vjet")
        self._parent_package = parent
        self._saved_parent_attrs = {}
        if parent is not None:
            for short_name in ("engine", "server", "rerank", "multimodal"):
                self._saved_parent_attrs[short_name] = parent.__dict__.get(
                    short_name, _MISSING
                )

        self.addCleanup(self._restore_fake_modules)
        sys.modules.update(modules)
        if parent is not None:
            for name, module in modules.items():
                setattr(parent, name.rsplit(".", 1)[1], module)

    @staticmethod
    def _make_module(name: str, attr: str, value) -> types.ModuleType:
        module = types.ModuleType(name)
        setattr(module, attr, value)
        return module

    def _restore_fake_modules(self) -> None:
        for name, old_value in self._saved_modules.items():
            if old_value is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_value
        if self._parent_package is not None:
            for attr, old_value in self._saved_parent_attrs.items():
                if old_value is _MISSING:
                    self._parent_package.__dict__.pop(attr, None)
                else:
                    setattr(self._parent_package, attr, old_value)

    def _run_main(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = main(argv)
        return result, out.getvalue(), err.getvalue()

    def _assert_main_system_exit_nonzero(self, argv: list[str]) -> str:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                main(argv)
        code = ctx.exception.code
        self.assertIsInstance(code, int)
        self.assertNotEqual(code, 0)
        self.assertEqual(out.getvalue(), "")
        self.assertTrue(err.getvalue().strip())
        return err.getvalue()

    def _only_engine(self) -> FakeEngine:
        self.assertEqual(len(FakeEngine.instances), 1)
        return FakeEngine.instances[0]

    @staticmethod
    def _calls_to(engine: FakeEngine, method_name: str) -> list[tuple[str, tuple, dict]]:
        return [call for call in engine.calls if call[0] == method_name]

    def _assert_single_encode_call(
        self,
        engine: FakeEngine,
        method_name: str,
        texts: list[str],
        batch_size: int,
        query: bool,
    ) -> None:
        calls = self._calls_to(engine, method_name)
        self.assertEqual(len(calls), 1)
        _, call_args, call_kwargs = calls[0]
        self.assertEqual(call_args, (texts,))
        self.assertEqual(set(call_kwargs), {"batch_size", "query"})
        self.assertEqual(call_kwargs["batch_size"], batch_size)
        self.assertIs(type(call_kwargs["batch_size"]), int)
        self.assertIs(call_kwargs["query"], query)
        for other in ("encode", "encode_sparse", "encode_colbert"):
            if other != method_name:
                self.assertEqual(self._calls_to(engine, other), [])

    def _assert_encode_runtime_error(self, extra_args: list[str], method_name: str) -> None:
        FakeEngine.errors[method_name] = RuntimeError("boom")
        rc, out, err = self._run_main(
            ["encode", "--model", "m", "--text", "a", *extra_args]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 1)
        engine = self._only_engine()
        self.assertEqual(len(self._calls_to(engine, method_name)), 1)
        self.assertGreaterEqual(engine.close_calls, 1)
        self.assertIn("boom", err)
        self.assertEqual(out, "")

    # ------------------------------------------------------------------ parser

    def test_parser_has_serve_and_encode_subcommands(self) -> None:
        parser = build_parser()
        self.assertIsInstance(parser, argparse.ArgumentParser)
        choices: dict[str, object] = {}
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                choices.update(action.choices)
        self.assertTrue({"serve", "encode"}.issubset(choices.keys()))

        serve_args = parser.parse_args(["serve", "--model", "m"])
        self.assertEqual(serve_args.command, "serve")
        self.assertEqual(serve_args.host, "127.0.0.1")
        self.assertEqual(serve_args.port, 8000)
        self.assertIs(type(serve_args.port), int)

        encode_args = parser.parse_args(["encode", "--model", "m"])
        self.assertEqual(encode_args.command, "encode")

    def test_main_without_subcommand_exits_nonzero(self) -> None:
        self._assert_main_system_exit_nonzero([])

    def test_encode_parser_defaults(self) -> None:
        args = build_parser().parse_args(["encode", "--model", "m"])
        self.assertEqual(args.command, "encode")
        self.assertEqual(args.model, "m")
        self.assertIsNone(args.texts)
        self.assertIsNone(args.file)
        self.assertIs(args.query, False)
        self.assertIs(args.sparse, False)
        self.assertIs(args.colbert, False)
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.batch_size, 16)
        self.assertIs(type(args.batch_size), int)
        self.assertIsNone(args.output)
        self.assertIs(args.local_files_only, False)

    def test_encode_parser_options_and_aliases(self) -> None:
        args = build_parser().parse_args(
            [
                "encode",
                "--model",
                "my-model",
                "--text",
                "first",
                "--text",
                "second",
                "--file",
                "input.txt",
                "--query",
                "--sparse",
                "--colbert",
                "--device",
                "cpu",
                "--batch-size",
                "7",
                "--local-files-only",
                "-o",
                "short.json",
            ]
        )
        self.assertEqual(args.model, "my-model")
        self.assertEqual(args.texts, ["first", "second"])
        self.assertEqual(args.file, "input.txt")
        self.assertIs(args.query, True)
        self.assertIs(args.sparse, True)
        self.assertIs(args.colbert, True)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.batch_size, 7)
        self.assertIs(type(args.batch_size), int)
        self.assertEqual(args.output, "short.json")
        self.assertIs(args.local_files_only, True)

        long_output = build_parser().parse_args(
            ["encode", "--model", "m", "--output", "long.json"]
        )
        self.assertEqual(long_output.output, "long.json")

    def test_model_required_for_both_subcommands(self) -> None:
        self._assert_main_system_exit_nonzero(["encode", "--text", "a"])
        self._assert_main_system_exit_nonzero(["serve"])

    # ------------------------------------------------------- encode passthrough

    def test_encode_dense_passes_batch_size_and_query_true(self) -> None:
        rc, out, err = self._run_main(
            [
                "encode",
                "--model",
                "m",
                "--text",
                "a",
                "--batch-size",
                "7",
                "--query",
            ]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertTrue(out.endswith("\n"))
        engine = self._only_engine()
        self._assert_single_encode_call(engine, "encode", ["a"], 7, True)
        self.assertEqual(engine.close_calls, 1)

    def test_encode_dense_default_batch_size_and_query_false(self) -> None:
        rc, _, err = self._run_main(["encode", "--model", "m", "--text", "a"])
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        engine = self._only_engine()
        self._assert_single_encode_call(engine, "encode", ["a"], 16, False)
        self.assertEqual(engine.kwargs.get("device"), "cuda")
        self.assertIs(engine.kwargs.get("local_files_only"), False)
        self.assertEqual(engine.close_calls, 1)

    def test_encode_sparse_passes_batch_size_and_query(self) -> None:
        for use_query, expected_query in ((True, True), (False, False)):
            argv = [
                "encode",
                "--model",
                "m",
                "--text",
                "a",
                "--sparse",
                "--batch-size",
                "7",
            ]
            if use_query:
                argv.append("--query")
            before = len(FakeEngine.instances)
            rc, out, err = self._run_main(argv)
            self.assertIs(type(rc), int)
            self.assertEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(len(FakeEngine.instances), before + 1)
            engine = FakeEngine.instances[-1]
            self._assert_single_encode_call(
                engine, "encode_sparse", ["a"], 7, expected_query
            )
            self.assertEqual(engine.close_calls, 1)
            payload = json.loads(out)
            self.assertIs(payload["sparse"], True)
            self.assertIs(payload["query"], expected_query)

    def test_encode_colbert_passes_batch_size_and_query(self) -> None:
        for use_query, expected_query in ((True, True), (False, False)):
            argv = [
                "encode",
                "--model",
                "m",
                "--text",
                "a",
                "--colbert",
                "--batch-size",
                "7",
            ]
            if use_query:
                argv.append("--query")
            before = len(FakeEngine.instances)
            rc, out, err = self._run_main(argv)
            self.assertIs(type(rc), int)
            self.assertEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(len(FakeEngine.instances), before + 1)
            engine = FakeEngine.instances[-1]
            self._assert_single_encode_call(
                engine, "encode_colbert", ["a"], 7, expected_query
            )
            self.assertEqual(engine.close_calls, 1)
            payload = json.loads(out)
            self.assertIs(payload["colbert"], True)
            self.assertIs(payload["sparse"], False)
            self.assertIs(payload["query"], expected_query)
            self.assertEqual(payload["data"], [[[0.1, 0.2], [0.3, 0.4]]])

    # --------------------------------------------------------- encode outputs

    def test_encode_stdout_json_contract(self) -> None:
        rc, out, err = self._run_main(
            ["encode", "--model", "my-model", "--text", "café", "--query"]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertTrue(out.endswith("\n"))
        self.assertEqual(len(out.splitlines()), 1)
        payload = json.loads(out)
        required_keys = {"model", "query", "sparse", "colbert", "data"}
        self.assertTrue(required_keys.issubset(payload.keys()))
        self.assertEqual(payload["model"], "my-model")
        self.assertIs(payload["query"], True)
        self.assertIs(payload["sparse"], False)
        self.assertIs(payload["colbert"], False)
        self.assertEqual(payload["data"], [[0.125, 0.25, 0.5]])
        self.assertEqual(self._only_engine().close_calls, 1)

    def test_encode_sparse_json_stringifies_keys(self) -> None:
        rc, out, err = self._run_main(
            ["encode", "--model", "m", "--text", "a", "--sparse"]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertEqual(len(out.splitlines()), 1)
        self.assertIn('"10"', out)
        payload = json.loads(out)
        self.assertTrue({"model", "query", "sparse", "colbert", "data"} <= set(payload))
        self.assertEqual(payload["model"], "m")
        self.assertIs(payload["query"], False)
        self.assertIs(payload["sparse"], True)
        self.assertIs(payload["colbert"], False)
        self.assertEqual(payload["data"], [{"10": 0.5, "42": 0.25}])
        self.assertEqual(list(payload["data"][0].keys()), ["10", "42"])

    def test_encode_sparse_single_dict_json_result(self) -> None:
        FakeEngine.sparse_return = {10: 1.5, 7: 0.75}
        rc, out, err = self._run_main(
            ["encode", "--model", "m", "--text", "a", "--sparse", "--query"]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertIs(payload["sparse"], True)
        self.assertIs(payload["query"], True)
        self.assertEqual(payload["data"], {"10": 1.5, "7": 0.75})
        self.assertTrue(all(isinstance(k, str) for k in payload["data"]))

    def test_encode_output_file_matches_json_line_and_silences_stdout(self) -> None:
        base_argv = ["encode", "--model", "m", "--text", "a", "--query"]
        rc, expected_stdout, err = self._run_main(base_argv)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertTrue(expected_stdout.endswith("\n"))
        self.assertEqual(len(expected_stdout.splitlines()), 1)

        for option in ("-o", "--output"):
            with self.subTest(option=option):
                target = self.temp_path / f"result-{option.lstrip('-')}.json"
                rc, out, err = self._run_main(
                    [*base_argv, option, str(target)]
                )
                self.assertIs(type(rc), int)
                self.assertEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertEqual(err, "")
                written = target.read_text(encoding="utf-8")
                self.assertTrue(written.endswith("\n"))
                self.assertFalse(written.endswith("\n\n"))
                self.assertEqual(written, expected_stdout)
                self.assertEqual(json.loads(written), json.loads(expected_stdout))

    # ---------------------------------------------------------- text handling

    def test_collect_texts_order_and_crlf_only_strip(self) -> None:
        file_path = self.temp_path / "lines.txt"
        file_path.write_bytes(b" line1 \r\n\t\nline2\n")
        rc, _, err = self._run_main(
            [
                "encode",
                "--model",
                "m",
                "--text",
                "t1",
                "--text",
                "t2",
                "--file",
                str(file_path),
            ]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        engine = self._only_engine()
        # _collect_texts rstrips only "\r\n", skips whitespace-only lines via
        # line.strip(), and preserves surrounding spaces on non-empty lines.
        self._assert_single_encode_call(
            engine,
            "encode",
            ["t1", "t2", " line1 ", "line2"],
            16,
            False,
        )
        self.assertEqual(engine.close_calls, 1)

    def test_collect_texts_rejects_missing_input(self) -> None:
        self._assert_main_system_exit_nonzero(["encode", "--model", "m"])

    def test_collect_texts_rejects_whitespace_only_file(self) -> None:
        file_path = self.temp_path / "blank.txt"
        file_path.write_bytes(b"\n   \r\n\t\r\n")
        self._assert_main_system_exit_nonzero(
            ["encode", "--model", "m", "--file", str(file_path)]
        )

    # --------------------------------------------------- construction & errors

    def test_encode_forwards_device_and_local_files_only(self) -> None:
        rc, out, err = self._run_main(
            [
                "encode",
                "--model",
                "m",
                "--text",
                "a",
                "--device",
                "cpu",
                "--local-files-only",
            ]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertTrue(out)
        engine = self._only_engine()
        self.assertEqual(engine.args, ("m",))
        self.assertIn("device", engine.kwargs)
        self.assertIn("local_files_only", engine.kwargs)
        self.assertEqual(engine.kwargs["device"], "cpu")
        self.assertIs(engine.kwargs["local_files_only"], True)
        self.assertEqual(engine.close_calls, 1)

    def test_encode_dense_failure_closes_and_reports_stderr(self) -> None:
        self._assert_encode_runtime_error(["--batch-size", "7"], "encode")

    def test_encode_sparse_failure_closes_and_reports_stderr(self) -> None:
        self._assert_encode_runtime_error(["--sparse"], "encode_sparse")

    def test_encode_colbert_failure_closes_and_reports_stderr(self) -> None:
        self._assert_encode_runtime_error(["--colbert"], "encode_colbert")

    def test_encode_backend_onnx_routes_without_torch(self) -> None:
        class FakeOnnxEngine(FakeEngine):
            instances: list = []

            def encode(self, *args, **kwargs):
                self._record("encode", args, kwargs)
                return [[0.5, 0.25]]

        mod = self._make_module("vjet.onnx_backend", "OnnxEmbeddingEngine", FakeOnnxEngine)
        parent = sys.modules.get("vjet")
        with mock.patch.dict(sys.modules, {"vjet.onnx_backend": mod}):
            if parent is not None:
                with mock.patch.object(parent, "onnx_backend", mod, create=True):
                    code, out, err = self._run_main([
                        "encode", "--model", "onnx-dir", "--text", "hi",
                        "--backend", "onnx", "--device", "cpu",
                    ])
                    self.assertEqual(code, 0, err)
                    payload = json.loads(out)
                    self.assertEqual(payload["backend"], "onnx")
                    self.assertEqual(payload["data"], [[0.5, 0.25]])
                    self.assertEqual(FakeEngine.instances, [])
                    self.assertEqual(len(FakeOnnxEngine.instances), 1)
                    self.assertEqual(FakeOnnxEngine.instances[0].close_count, 1)
                    code_bad, _, err_bad = self._run_main([
                        "encode", "--model", "onnx-dir", "--text", "hi",
                        "--backend", "onnx", "--sparse",
                    ])
                    self.assertEqual(code_bad, 1)
                    self.assertIn("dense", err_bad)
                    self.assertNotIn("Traceback", err_bad)

    def test_rerank_parser_and_cli_top_k_and_close(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["rerank", "--model", "m", "--query", "q"])
        self.assertEqual(args.command, "rerank")
        self.assertIsNone(args.top_k)
        self.assertEqual(args.backend, "auto")

        rc, out, err = self._run_main(
            [
                "rerank",
                "--model",
                "m",
                "--query",
                "capital?",
                "--doc",
                "short",
                "--doc",
                "a much longer document",
                "--top-k",
                "1",
                "--device",
                "cpu",
                "--local-files-only",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(len(payload["data"]), 1)
        self.assertEqual(payload["data"][0]["index"], 1)
        self.assertEqual(len(FakeReranker.instances), 1)
        rr = FakeReranker.instances[0]
        self.assertEqual(rr.close_calls, 1)
        self.assertEqual(rr.kwargs["device"], "cpu")
        self.assertIs(rr.kwargs["local_files_only"], True)
        self.assertEqual(rr.rank_calls[0][2]["top_k"], 1)

    def test_rerank_requires_documents_and_propagates_rank_error(self) -> None:
        self._assert_main_system_exit_nonzero(
            ["rerank", "--model", "m", "--query", "q"]
        )
        FakeReranker.rank_error = RuntimeError("rank boom")
        rc, out, err = self._run_main(
            ["rerank", "--model", "m", "--query", "q", "--doc", "doc"]
        )
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("rank boom", err)
        self.assertEqual(FakeReranker.instances[0].close_calls, 1)

    # ------------------------------------------------------------------ serve

    def test_serve_lifecycle_and_server_kwargs(self) -> None:
        rc, out, err = self._run_main(
            [
                "serve",
                "--model",
                "m",
                "--host",
                "127.0.0.1",
                "--port",
                "8123",
            ]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertEqual(err, "")

        engine = self._only_engine()
        self.assertGreaterEqual(engine.close_calls, 1)
        self.assertEqual(self.fake_server.serve_forever_calls, 1)
        self.assertEqual(self.fake_server.server_close_calls, 1)

        self.assertEqual(len(self.tei_factory.calls), 1)
        factory_args, factory_kwargs = self.tei_factory.calls[0]
        self.assertEqual(len(factory_args), 1)
        self.assertIs(factory_args[0], engine)
        self.assertEqual(factory_kwargs["host"], "127.0.0.1")
        self.assertEqual(factory_kwargs["port"], 8123)
        self.assertIs(type(factory_kwargs["port"]), int)
        self.assertEqual(factory_kwargs["default_model"], "m")
        self.assertIsNone(factory_kwargs["reranker"])
        self.assertIsNone(factory_kwargs["multi_encoder"])

    def test_serve_colbert_missing_projection_fails_and_closes(self) -> None:
        FakeEngine.colbert_linear_value = None
        rc, _, err = self._run_main(["serve", "--model", "m", "--colbert"])
        self.assertIs(type(rc), int)
        self.assertNotEqual(rc, 0)
        engine = self._only_engine()
        self.assertIsNone(engine.colbert_linear)
        self.assertGreaterEqual(engine.close_calls, 1)
        self.assertEqual(self.tei_factory.calls, [])
        self.assertEqual(self.fake_server.serve_forever_calls, 0)
        self.assertTrue(err.strip())

    def test_serve_colbert_with_projection_serves_and_closes(self) -> None:
        marker = object()
        FakeEngine.colbert_linear_value = marker
        rc, out, err = self._run_main(["serve", "--model", "m", "--colbert"])
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertEqual(err, "")
        engine = self._only_engine()
        self.assertIs(engine.colbert_linear, marker)
        self.assertGreaterEqual(engine.close_calls, 1)
        self.assertEqual(self.fake_server.serve_forever_calls, 1)
        self.assertEqual(self.fake_server.server_close_calls, 1)
        self.assertEqual(len(self.tei_factory.calls), 1)
        _, kwargs = self.tei_factory.calls[0]
        self.assertEqual(kwargs["host"], "127.0.0.1")
        self.assertEqual(kwargs["port"], 8000)
        self.assertEqual(kwargs["default_model"], "m")

    def test_serve_server_start_failure_closes_engine(self) -> None:
        self.tei_factory.error = RuntimeError("start fail")
        rc, out, err = self._run_main(["serve", "--model", "m"])
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 1)
        engine = self._only_engine()
        self.assertGreaterEqual(engine.close_calls, 1)
        self.assertEqual(self.fake_server.serve_forever_calls, 0)
        self.assertEqual(len(self.tei_factory.calls), 1)
        self.assertIn("start fail", err)
        self.assertEqual(out, "")

    def test_serve_reranker_failure_closes_engine(self) -> None:
        FakeReranker.error = RuntimeError("rerank start fail")
        rc, out, err = self._run_main(
            ["serve", "--model", "m", "--rerank-model", "rerank-model"]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 1)
        engine = self._only_engine()
        self.assertGreaterEqual(engine.close_calls, 1)
        self.assertEqual(self.tei_factory.calls, [])
        self.assertEqual(self.fake_server.serve_forever_calls, 0)
        self.assertIn("rerank start fail", err)
        self.assertEqual(out, "")

    def test_serve_wires_and_closes_reranker_and_multimodal(self) -> None:
        rc, out, err = self._run_main(
            [
                "serve",
                "--model",
                "m",
                "--rerank-model",
                "rerank-model",
                "--multimodal-model",
                "mm-model",
                "--device",
                "cpu",
                "--local-files-only",
            ]
        )
        self.assertIs(type(rc), int)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertEqual(err, "")

        engine = self._only_engine()
        self.assertEqual(engine.kwargs["device"], "cpu")
        self.assertIs(engine.kwargs["local_files_only"], True)
        self.assertEqual(engine.close_calls, 1)

        self.assertEqual(len(FakeReranker.instances), 1)
        reranker = FakeReranker.instances[0]
        self.assertEqual(reranker.args, ("rerank-model",))
        self.assertEqual(reranker.kwargs["device"], "cpu")
        self.assertIs(reranker.kwargs["local_files_only"], True)
        self.assertEqual(reranker.close_calls, 1)

        self.assertEqual(len(FakeMultiModalEncoder.instances), 1)
        multi = FakeMultiModalEncoder.instances[0]
        self.assertEqual(multi.kwargs["model_path"], "mm-model")
        self.assertEqual(multi.kwargs["device"], "cpu")
        self.assertIs(multi.kwargs["local_files_only"], True)
        self.assertEqual(multi.close_calls, 1)

        self.assertEqual(len(self.tei_factory.calls), 1)
        _, kwargs = self.tei_factory.calls[0]
        self.assertIs(kwargs["reranker"], reranker)
        self.assertIs(kwargs["multi_encoder"], multi)
        self.assertEqual(self.fake_server.serve_forever_calls, 1)
        self.assertEqual(self.fake_server.server_close_calls, 1)

    def test_bench_reports_throughput_and_optional_padded_comparison(self) -> None:
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: False,
                synchronize=lambda: None,
                reset_peak_memory_stats=lambda: None,
                max_memory_allocated=lambda: 0,
            )
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            rc, out, err = self._run_main(
                [
                    "bench",
                    "--model",
                    "bench-model",
                    "--device",
                    "cpu",
                    "--num-texts",
                    "8",
                    "--batch-size",
                    "4",
                    "--warmup",
                    "1",
                    "--runs",
                    "2",
                    "--compare-padded",
                    "--local-files-only",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(payload["model"], "bench-model")
        self.assertEqual(payload["backend"], "torch")
        self.assertEqual(payload["num_texts"], 8)
        self.assertEqual(payload["dim"], 3)
        self.assertGreater(payload["texts_per_sec"], 0.0)
        self.assertIn("padded_median_ms", payload)
        self.assertIn("packed_vs_padded_speedup", payload)
        self.assertAlmostEqual(payload["min_cos_vs_padded"], 1.0, places=5)
        engine = self._only_engine()
        self.assertEqual(engine.close_calls, 1)


if __name__ == "__main__":
    unittest.main()
