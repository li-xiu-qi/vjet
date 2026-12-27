"""Command-line interface for serving and encoding with the embedding engine."""

import argparse
import json
import os
import signal
import sys
import threading
from collections.abc import Sequence
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with ``serve``, ``encode`` and ``rerank`` subcommands."""
    parser = argparse.ArgumentParser(
        prog="vjet",
        description="Inference engine for embedding (dense/sparse/ColBERT), multimodal embedding and reranking.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="start an HTTP embedding server")
    serve.add_argument("--model", type=str, required=True)
    serve.add_argument("--host", type=str, default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", type=str, default="cuda")
    serve.add_argument("--backend", type=str, choices=("auto", "torch", "onnx"), default="auto")
    serve.add_argument("--rerank-model", type=str, default=None)
    serve.add_argument("--multimodal-model", type=str, default=None)
    serve.add_argument("--colbert", action="store_true", help="load ColBERT projection head for token vectors")
    serve.add_argument("--api-key", type=str, default=None, help="Bearer API key (or VJET_API_KEY)")
    serve.add_argument("--cors-origins", type=str, default=None, help="Comma-separated allowed CORS origins (e.g. '*')")
    serve.add_argument("--max-queue", type=int, default=128, help="Max concurrent in-flight POST requests before 429 (0=unlimited)")
    serve.add_argument("--access-log", action="store_true", help="Emit JSON access logs to stderr")
    serve.add_argument("--local-files-only", action="store_true", help="do not contact the Hugging Face Hub")

    encode = subparsers.add_parser("encode", help="encode texts to embeddings")
    encode.add_argument("--model", type=str, required=True)
    encode.add_argument(
        "--text",
        action="append",
        dest="texts",
        help="text to encode; repeatable",
    )
    encode.add_argument(
        "--file",
        type=str,
        default=None,
        help="UTF-8 file with one text per line",
    )
    encode.add_argument("--query", action="store_true")
    encode.add_argument(
        "--sparse",
        action="store_true",
        help="output sparse lexical weights instead of dense",
    )
    encode.add_argument(
        "--colbert",
        action="store_true",
        help="output token-level ColBERT multi-vectors",
    )
    encode.add_argument("--device", type=str, default="cuda")
    encode.add_argument("--backend", type=str, choices=("auto", "torch", "onnx"), default="auto")
    encode.add_argument("--batch-size", type=int, default=16)
    encode.add_argument("--output", "-o", default=None)
    encode.add_argument("--local-files-only", action="store_true", help="do not contact the Hugging Face Hub")

    rerank = subparsers.add_parser("rerank", help="rank documents for a query")
    rerank.add_argument("--model", type=str, required=True)
    rerank.add_argument("--query", type=str, required=True, help="query text")
    rerank.add_argument(
        "--doc",
        action="append",
        dest="docs",
        help="document text to rank; repeatable",
    )
    rerank.add_argument(
        "--file",
        type=str,
        default=None,
        help="UTF-8 file with one document per line",
    )
    rerank.add_argument("--top-k", type=int, default=None, help="keep only top K results")
    rerank.add_argument("--device", type=str, default="cuda")
    rerank.add_argument("--backend", type=str, choices=("auto", "torch", "onnx"), default="auto")
    rerank.add_argument("--batch-size", type=int, default=16)
    rerank.add_argument("--output", "-o", default=None)
    rerank.add_argument("--local-files-only", action="store_true", help="do not contact the Hugging Face Hub")

    return parser


def _collect_texts(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[str]:
    texts: list[str] = list(args.texts or [])
    if args.file is not None:
        try:
            with open(args.file, encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.rstrip("\r\n")
                    if line.strip():
                        texts.append(line)
        except OSError as exc:
            parser.error(f"unable to read --file {args.file!r}: {exc}")
    if not texts:
        parser.error("at least one of --text or --file with non-empty texts is required")
    return texts


def _to_dense_list(raw: Any) -> list[Any]:
    if hasattr(raw, "tolist"):
        return raw.tolist()
    return [row.tolist() if hasattr(row, "tolist") else list(row) for row in raw]


def _close_quietly(resource: Any) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _use_onnx_backend(model: str, backend: str) -> bool:
    if backend == "onnx":
        return True
    if backend == "auto" and os.path.isdir(model):
        from vjet.onnx_backend import _DEFAULT_ONNX_CANDIDATES

        has_onnx = any(os.path.isfile(os.path.join(model, rel)) for rel in _DEFAULT_ONNX_CANDIDATES)
        has_pt = any(
            os.path.isfile(os.path.join(model, f))
            for f in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
        )
        return has_onnx and not has_pt
    return False


def _run_encode(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    texts = _collect_texts(parser, args)

    engine: Any = None
    use_onnx = False
    try:
        use_onnx = _use_onnx_backend(args.model, args.backend)
        if use_onnx:
            if args.sparse or args.colbert:
                raise ValueError("ONNX encode outputs dense vectors only; omit --sparse/--colbert or pass --backend torch")
            from vjet.onnx_backend import OnnxEmbeddingEngine

            engine = OnnxEmbeddingEngine(
                args.model, device=args.device, local_files_only=args.local_files_only
            )
            result = _to_dense_list(
                engine.encode(texts, query=args.query, batch_size=args.batch_size, return_tensors="np")
            )
        else:
            from vjet.engine import EmbeddingEngine

            engine = EmbeddingEngine(args.model, device=args.device, local_files_only=args.local_files_only)
            if args.colbert:
                result = engine.encode_colbert(texts, query=args.query, batch_size=args.batch_size)
            elif args.sparse:
                raw_sparse = engine.encode_sparse(texts, query=args.query, batch_size=args.batch_size)
                if isinstance(raw_sparse, dict):
                    result: Any = {str(k): float(v) for k, v in raw_sparse.items()}
                else:
                    result = [
                        {str(k): float(v) for k, v in item.items()} for item in raw_sparse
                    ]
            else:
                result = _to_dense_list(engine.encode(texts, query=args.query, batch_size=args.batch_size))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            _close_quietly(engine)

    payload = {
        "model": args.model,
        "backend": "onnx" if use_onnx else "torch",
        "query": args.query,
        "sparse": args.sparse,
        "colbert": args.colbert,
        "data": result,
    }
    return _emit_json(payload, args.output)


def _emit_json(payload: dict[str, Any], output: str | None) -> int:
    line = json.dumps(payload)
    if output is not None:
        try:
            with open(output, "w", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            print(f"error: unable to write output file {output!r}: {exc}", file=sys.stderr)
            return 1
    else:
        print(line)
    return 0


def _run_rerank(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    docs = list(args.docs or [])
    if args.file is not None:
        try:
            with open(args.file, encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.rstrip("\r\n")
                    if line.strip():
                        docs.append(line)
        except OSError as exc:
            parser.error(f"unable to read --file {args.file!r}: {exc}")
    if not docs:
        parser.error("at least one of --doc or --file with non-empty documents is required")

    reranker: Any = None
    use_onnx = False
    try:
        use_onnx = _use_onnx_backend(args.model, args.backend)
        if use_onnx:
            from vjet.onnx_backend import OnnxReranker

            reranker = OnnxReranker(
                args.model, device=args.device, local_files_only=args.local_files_only
            )
        else:
            from vjet.rerank import CrossEncoderReranker

            reranker = CrossEncoderReranker(
                args.model, device=args.device, local_files_only=args.local_files_only
            )
        result = reranker.rank(
            args.query, docs, top_k=args.top_k, batch_size=args.batch_size
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if reranker is not None:
            _close_quietly(reranker)

    payload = {
        "model": args.model,
        "query": args.query,
        "backend": "onnx" if use_onnx else "torch",
        "data": result,
    }
    return _emit_json(payload, args.output)


def _run_serve(args: argparse.Namespace) -> int:
    from vjet.server import create_server

    engine = None
    reranker = None
    multi_encoder = None
    backend = getattr(args, "backend", "auto")
    use_onnx = False

    try:
        use_onnx = _use_onnx_backend(args.model, backend)
        if use_onnx:
            from vjet.onnx_backend import OnnxEmbeddingEngine

            engine = OnnxEmbeddingEngine(
                args.model, device=args.device, local_files_only=args.local_files_only
            )
        else:
            from vjet.engine import EmbeddingEngine

            engine = EmbeddingEngine(
                args.model, device=args.device, local_files_only=args.local_files_only
            )
            if args.colbert and getattr(engine, "colbert_linear", None) is None:
                raise ValueError("--colbert requires colbert_linear.pt in the model directory")
        if args.rerank_model:
            if use_onnx:
                from vjet.onnx_backend import OnnxReranker

                reranker = OnnxReranker(
                    args.rerank_model, device=args.device, local_files_only=args.local_files_only
                )
            else:
                from vjet.rerank import CrossEncoderReranker

                reranker = CrossEncoderReranker(
                    args.rerank_model, device=args.device, local_files_only=args.local_files_only
                )
        if args.multimodal_model:
            from vjet.multimodal import MultiModalEncoder

            multi_encoder = MultiModalEncoder(
                model_path=args.multimodal_model, device=args.device, local_files_only=args.local_files_only
            )
        api_key = getattr(args, "api_key", None) or os.environ.get("VJET_API_KEY")
        raw_cors = getattr(args, "cors_origins", None)
        cors_origins = [s.strip() for s in raw_cors.split(",") if s.strip()] if raw_cors else None
        server = create_server(
            engine,
            host=args.host,
            port=args.port,
            default_model=args.model,
            reranker=reranker,
            multi_encoder=multi_encoder,
            api_key=api_key,
            cors_origins=cors_origins,
            max_queue=int(getattr(args, "max_queue", 128)),
            access_log=bool(getattr(args, "access_log", False)),
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        _close_quietly(reranker)
        _close_quietly(multi_encoder)
        _close_quietly(engine)
        return 1

    # Graceful shutdown on SIGINT / SIGTERM
    def _trigger_shutdown(*_a: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _trigger_shutdown)
            except (OSError, ValueError):
                pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _close_quietly(engine)
        _close_quietly(reranker)
        _close_quietly(multi_encoder)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    if argv is None and hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "encode":
        return _run_encode(parser, args)
    if args.command == "rerank":
        return _run_rerank(parser, args)
    return _run_serve(args)
