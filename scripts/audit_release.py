#!/usr/bin/env python3
"""Release audit for a repository checkout (pure standard library, read-only)."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib
import urllib.parse
from typing import Any

sys.dont_write_bytecode = True

_LINK_RE = re.compile(r"\[[^\]]*\]\(\s*([^)\s]+)(?:\s+[^)]*)?\)")
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\n(.*?)```", re.S)
_FLAG_RE = re.compile(r"(?<![\w])--[A-Za-z0-9][A-Za-z0-9-]*")
_EXTRA_RE = re.compile(r"\.\[([A-Za-z0-9_,.-]+)\]")
_CMD_RE = re.compile(r"(?<![\w-])vjet(?![\w-])")
_ENTRY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*):([A-Za-z_][A-Za-z0-9_]*)$")

_PROBE_COMMON = r"""
import pathlib
import sys

class _BlockHeavy:
    NAMES = {"torch", "numpy", "transformers", "triton", "peft", "huggingface_hub"}
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.NAMES:
            raise ImportError("blocked heavy dep: " + fullname)
        return None

sys.meta_path.insert(0, _BlockHeavy())
_root = pathlib.Path(sys.argv[1])
_src = _root / "src"
sys.path.insert(0, str(_src if _src.is_dir() else _root))
"""

_PROBE_INIT = _PROBE_COMMON + r"""
import vjet
v = vjet.__version__
assert isinstance(v, str) and v, "vjet.__version__ must be a non-empty str"
"""

_PROBE_CLI = _PROBE_COMMON + r"""
import vjet
import vjet.cli
p = vjet.cli.build_parser()
assert p is not None, "vjet.cli.build_parser() returned None"
"""


def _item(code: str, message: str, path: str) -> dict[str, str]:
    return {"code": str(code), "message": str(message), "path": str(path)}


def _rel(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except Exception:
        return os.path.relpath(str(path), str(root)).replace("\\", "/")


def _read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    buf = ""
    for raw in text.replace("\r\n", "\n").split("\n"):
        part = raw.strip()
        buf = (buf + " " + part) if buf else part
        if buf.endswith("\\"):
            buf = buf[:-1].rstrip()
            continue
        if buf:
            lines.append(buf)
        buf = ""
    if buf:
        lines.append(buf)
    return lines


def _check_pyproject(root: pathlib.Path) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    ppath = root / "pyproject.toml"
    data: Any = None
    reason = ""
    if not ppath.is_file():
        reason = "pyproject.toml is missing"
    else:
        try:
            data = tomllib.loads(_read_text(ppath))
        except Exception as exc:
            reason = f"invalid TOML in pyproject.toml: {exc}"
            data = None
    if data is not None:
        project = data.get("project") if isinstance(data, dict) else None
        if not isinstance(project, dict):
            reason = "pyproject.toml is missing [project] table"
        else:
            for key in ("name", "version"):
                val = project.get(key)
                if not isinstance(val, str) or not val.strip():
                    reason = f"pyproject.toml [project] missing non-empty {key!r}"
                    break
            else:
                return project, errors
    errors.append(_item("PYPROJECT_INVALID", reason or "pyproject.toml is invalid", "pyproject.toml"))
    return None, errors


def _check_script_entry(
    root: pathlib.Path, project: dict[str, Any]
) -> tuple[list[dict[str, str]], str | None]:
    errors: list[dict[str, str]] = []
    scripts = project.get("scripts")
    entry = scripts.get("vjet") if isinstance(scripts, dict) else None
    m = _ENTRY_RE.match(entry.strip()) if isinstance(entry, str) else None
    if not m:
        errors.append(
            _item(
                "SCRIPT_ENTRY_MISSING",
                f"invalid or missing [project.scripts] 'vjet' entry: {entry!r}",
                "pyproject.toml",
            )
        )
        return errors, None

    mod_name, func_name = m.group(1), m.group(2)
    rel_mod = mod_name.replace(".", "/") + ".py"
    src_dir = root / "src"
    candidate = src_dir / rel_mod
    if candidate.is_file():
        target = candidate
    elif not src_dir.exists() and (root / rel_mod).is_file():
        target = root / rel_mod
    else:
        errors.append(
            _item(
                "SCRIPT_ENTRY_MISSING",
                f"module file for entry point {entry!r} not found ({rel_mod})",
                "pyproject.toml",
            )
        )
        return errors, mod_name

    try:
        tree = ast.parse(_read_text(target))
    except Exception as exc:
        errors.append(
            _item("SCRIPT_ENTRY_MISSING", f"cannot parse entry module {rel_mod}: {exc}", _rel(target, root))
        )
        return errors, mod_name

    has_func = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name
        for node in tree.body
    )
    if not has_func:
        errors.append(
            _item(
                "SCRIPT_ENTRY_MISSING",
                f"top-level function {func_name!r} not found in {rel_mod}",
                _rel(target, root),
            )
        )
    return errors, mod_name


def _check_syntax(root: pathlib.Path, mod_name: str | None) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    src_dir = root / "src"
    if src_dir.is_dir():
        base = src_dir
    else:
        top_pkg = mod_name.split(".")[0] if mod_name else ""
        pkg_dir = root / top_pkg if top_pkg else None
        base = pkg_dir if pkg_dir is not None and pkg_dir.is_dir() else root

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not d.startswith(".git"))
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            fpath = pathlib.Path(dirpath) / fname
            try:
                ast.parse(fpath.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                errors.append(_item("SYNTAX_ERROR", f"syntax error in {_rel(fpath, root)}: {exc}", _rel(fpath, root)))
    return errors


def _subprocess_env() -> dict[str, str]:
    keep = {
        "PATH", "PATHEXT", "SYSTEMROOT", "SystemRoot", "WINDIR", "windir", "COMSPEC",
        "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "HOME", "USERPROFILE", "LOCALAPPDATA",
        "APPDATA", "PROGRAMDATA", "OS", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
        "PYTHONUTF8",
    }
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _check_lazy_import(root: pathlib.Path) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    try:
        target_arg = str(root.resolve())
    except Exception:
        target_arg = str(root)
    env = _subprocess_env()
    probes = (
        (_PROBE_INIT, "src/vjet/__init__.py", "__init__ import / __version__"),
        (_PROBE_CLI, "src/vjet/cli.py", "cli.build_parser()"),
    )
    for code, rel_path, label in probes:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-c", code, target_arg],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                env=env,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or "")[-300:]
                if not tail:
                    tail = (proc.stdout or "")[-300:]
                errors.append(
                    _item("LAZY_IMPORT_FAILED", f"{label} failed (rc={proc.returncode}): {tail}", rel_path)
                )
        except subprocess.TimeoutExpired as exc:
            raw_err = exc.stderr or b""
            if isinstance(raw_err, bytes):
                raw_err = raw_err.decode("utf-8", errors="replace")
            errors.append(
                _item("LAZY_IMPORT_FAILED", f"{label} timed out: {str(raw_err)[-300:]}", rel_path)
            )
        except Exception as exc:
            errors.append(_item("LAZY_IMPORT_FAILED", f"{label} probe error: {exc}", rel_path))
    return errors


_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".vitepress", "dist", "build"}
_IMG_RE = re.compile(r'<img[^>]+src=["\']([^"\']+)["\']')


def _iter_text_files(root: pathlib.Path, suffixes: tuple[str, ...]):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info"))
        for fname in sorted(filenames):
            if fname.lower().endswith(suffixes):
                yield pathlib.Path(dirpath) / fname


def _check_links(root: pathlib.Path) -> list[dict[str, str]]:
    """Validate relative Markdown links and local <img> sources across all Markdown files."""
    errors: list[dict[str, str]] = []
    if not (root / "README.md").is_file():
        errors.append(_item("BROKEN_LINK", "README.md missing", "README.md"))
    for rfile in _iter_text_files(root, (".md",)):
        rel_file = _rel(rfile, root)
        try:
            text = _read_text(rfile)
        except Exception as exc:
            errors.append(_item("BROKEN_LINK", f"unable to read {rel_file}: {exc}", rel_file))
            continue
        targets = _LINK_RE.findall(text) + _IMG_RE.findall(text)
        for target in targets:
            target = target.strip()
            m_self = re.match(r"^https://github\.com/li-xiu-qi/vjet/(?:blob|raw)/[^/]+/([^)\s\"']+)", target)
            if m_self:
                self_rel = urllib.parse.unquote(m_self.group(1))
                if not (root / self_rel).exists():
                    errors.append(_item("BROKEN_LINK", f"broken repo blob link: {self_rel}", rel_file))
                continue
            if target.startswith(("http://", "https://", "mailto:", "data:")) or target.startswith("#"):
                continue
            t = target.split("#", 1)[0].split("?", 1)[0]
            if not t:
                continue
            t = urllib.parse.unquote(t)
            try:
                if rel_file.startswith("docs/") and t.startswith("/"):
                    exists = (root / "docs" / "public" / t.lstrip("/")).resolve().exists()
                else:
                    exists = (rfile.parent / t).resolve().exists()
            except Exception:
                exists = False
            if not exists:
                errors.append(_item("BROKEN_LINK", f"broken link target: {target}", rel_file))
    return errors


_PRIVACY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private root home path", re.compile(r"(?<![\w.])/root/[A-Za-z0-9_.-]+")),
    ("private user path", re.compile(r"(?:C:[/\\]Users[/\\]ke\b|/home/ke\b|/Users/ke\b)", re.I)),
    ("internal machine codename", re.compile(r"\b(?:ke2|ke3|KE2|KE3)\b")),
    ("private LAN IP", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("private workspace identifier", re.compile(r"obsidian_projects|pkm-hub|private_vault|项目运营|embedding-engine-product-design")),
)


def _check_privacy(root: pathlib.Path) -> list[dict[str, str]]:
    """Block personal machine paths, internal host codenames and private workspace identifiers."""
    errors: list[dict[str, str]] = []
    suffixes = (".py", ".md", ".json", ".toml", ".yml", ".yaml", ".svg", ".txt", ".mts", ".ts", ".mjs", ".html")
    for fpath in _iter_text_files(root, suffixes):
        rel_file = _rel(fpath, root)
        if rel_file == "scripts/audit_release.py":
            continue  # this script holds the literal deny patterns
        text = _read_text(fpath)
        for label, pat in _PRIVACY_RULES:
            m = pat.search(text)
            if m:
                errors.append(_item("PRIVACY_LEAK", f"{label} matched: {m.group(0)!r}", rel_file))
    return errors


_PROBE_ONNX_ISOLATED = _PROBE_COMMON + r"""
import json
import tempfile
from types import SimpleNamespace

class _BlockOnnxHeavy:
    NAMES = {"torch", "transformers", "triton", "peft", "huggingface_hub"}
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.NAMES:
            raise ImportError("blocked heavy dep: " + fullname)
        return None

# unblock numpy (part of the lightweight [onnx] extra) while blocking torch/transformers
sys.meta_path[:] = [f for f in sys.meta_path if getattr(f, "NAMES", None) != {"torch", "numpy", "transformers", "triton", "peft", "huggingface_hub"}]
import importlib.util
if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("tokenizers") is None:
    print("SKIP: onnxruntime or tokenizers not installed")
    raise SystemExit(0)

sys.meta_path.insert(0, _BlockOnnxHeavy())
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer, models, pre_tokenizers

class _EmbSession:
    def __init__(self, path, sess_options=None, providers=None):
        self._providers = ["CPUExecutionProvider"]
    def get_providers(self):
        return self._providers
    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]
    def get_outputs(self):
        return [SimpleNamespace(name="last_hidden_state")]
    def run(self, names, inputs):
        n, l = inputs["input_ids"].shape
        return [np.ones((n, l, 4), dtype=np.float32)]

class _RerankSession(_EmbSession):
    def get_outputs(self):
        return [SimpleNamespace(name="logits")]
    def run(self, names, inputs):
        n = inputs["input_ids"].shape[0]
        return [np.zeros((n, 1), dtype=np.float32)]

ort.InferenceSession = _EmbSession
ort.get_available_providers = lambda: ["CPUExecutionProvider"]

import vjet.onnx_backend as ob

with tempfile.TemporaryDirectory() as td:
    root = pathlib.Path(td)
    (root / "1_Pooling").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": "bert", "hidden_size": 4, "num_attention_heads": 2,
        "num_hidden_layers": 1, "vocab_size": 32, "max_position_embeddings": 128,
        "architectures": ["BertModel"],
    }), encoding="utf-8")
    (root / "1_Pooling" / "config.json").write_text(json.dumps({"pooling_mode_cls_token": True}), encoding="utf-8")
    (root / "model.onnx").write_bytes(b"onnx-placeholder")
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))

    emb = ob.OnnxEmbeddingEngine(str(root), device="cpu")
    assert emb._fast_tok is not None, "Embedding engine must use Rust tokenizer when tokenizer.json exists"
    out = emb.encode(["hello"], return_tensors="np")
    assert out.shape == (1, 4), out.shape

    ort.InferenceSession = _RerankSession
    rr = ob.OnnxReranker(str(root), device="cpu")
    assert rr._fast_tok is not None, "Reranker must use Rust tokenizer when tokenizer.json exists"
    sc = rr.score("hello", ["hello world"])
    assert len(sc) == 1, sc
print("ONNX isolated probe OK")
"""


def _check_onnx_no_transformers(root: pathlib.Path) -> list[dict[str, str]]:
    """Verify ONNX runtime engines initialize without torch or transformers installed."""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _PROBE_ONNX_ISOLATED, str(root.resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        env=_subprocess_env(),
    )
    if proc.returncode != 0:
        return [
            _item(
                "ONNX_HEAVY_DEP_REQUIRED",
                f"ONNX engine failed without torch/transformers: {(proc.stderr or proc.stdout)[-400:]}",
                "src/vjet/onnx_backend.py",
            )
        ]
    return []


def _load_subcommand_flags(root: pathlib.Path) -> dict[str, set[str]]:
    cli_path = root / "src" / "vjet" / "cli.py"
    if not cli_path.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("_audit_cli", str(cli_path))
    if spec is None or spec.loader is None:
        return {}
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    src_str = str(root / "src")
    added_path = src_str not in sys.path
    if added_path:
        sys.path.insert(0, src_str)
    sys.modules["_audit_cli"] = mod
    try:
        spec.loader.exec_module(mod)
        build_parser = getattr(mod, "build_parser")
        parser = build_parser()
    finally:
        if added_path:
            try:
                sys.path.remove(src_str)
            except ValueError:
                pass
        sys.modules.pop("_audit_cli", None)
        sys.dont_write_bytecode = True

    flags: dict[str, set[str]] = {}
    for action in getattr(parser, "_actions", []):
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                opts = getattr(sub, "_option_string_actions", {})
                flags[name] = set(opts.keys())
    return flags


def _check_readme_flags(root: pathlib.Path) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    rfile = root / "README.md"
    if not rfile.is_file():
        return errors
    text = _read_text(rfile).replace("\r\n", "\n")
    logical: list[str] = []
    for block in _FENCE_RE.findall(text):
        logical.extend(_logical_lines(block))

    relevant: list[tuple[str, str]] = []
    for line in logical:
        if "vjet" not in line:
            continue
        m = _CMD_RE.search(line)
        if not m:
            continue
        rest = line[m.end():].split()
        if not rest:
            continue
        sub = rest[0].strip("\"'`")
        if sub in ("serve", "encode", "rerank"):
            relevant.append((sub, line))
    if not relevant:
        return errors

    try:
        allowed = _load_subcommand_flags(root)
    except (Exception, SystemExit):
        return errors
    if not allowed:
        return errors
    for sub, line in relevant:
        valid = allowed.get(sub)
        if valid is None:
            continue
        for flag in _FLAG_RE.findall(line):
            if flag not in valid:
                errors.append(
                    _item("README_UNKNOWN_FLAG", f"unknown flag {flag} for subcommand {sub}", "README.md")
                )
    return errors


def _check_extras(root: pathlib.Path, project: dict[str, Any]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    rfile = root / "README.md"
    if not rfile.is_file():
        return errors
    optional = project.get("optional-dependencies")
    known = set(optional.keys()) if isinstance(optional, dict) else set()
    for line in _logical_lines(_read_text(rfile)):
        if "pip install" not in line:
            continue
        for group in _EXTRA_RE.findall(line):
            for extra in group.split(","):
                extra = extra.strip()
                if extra and extra not in known:
                    errors.append(
                        _item(
                            "MISSING_EXTRA",
                            f"extra {extra} referenced in README is missing from [project.optional-dependencies]",
                            "README.md",
                        )
                    )
    return errors


def _check_placeholders(root: pathlib.Path) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    for name in ("README.md", "README.zh-CN.md"):
        rfile = root / name
        if rfile.is_file():
            try:
                if "PLACEHOLDER" in _read_text(rfile):
                    warnings.append(_item("PLACEHOLDER", f"{name} contains PLACEHOLDER text", name))
            except Exception:
                pass
    return warnings


_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def _parse_skill_frontmatter(text: str) -> tuple[dict[str, str], str | None]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, "missing leading --- frontmatter"
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, "missing closing --- frontmatter"
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line or line.startswith((" ", "\t")):
            continue
        key, val = line.split(":", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        fields[key.strip()] = val
    return fields, None


def _check_skills(root: pathlib.Path) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []

    claude_md = root / "CLAUDE.md"
    if not claude_md.is_file():
        errors.append(_item("SKILL_CLAUDE_STUB", "CLAUDE.md must exist and import @AGENTS.md", "CLAUDE.md"))
    else:
        body = _read_text(claude_md).replace("\r\n", "\n").strip()
        if body != "@AGENTS.md":
            errors.append(_item("SKILL_CLAUDE_STUB", "CLAUDE.md must contain only '@AGENTS.md'", "CLAUDE.md"))

    agents_md = root / "AGENTS.md"
    if agents_md.is_file():
        n_agents = len(_read_text(agents_md).replace("\r\n", "\n").splitlines())
        if n_agents > 200:
            errors.append(_item("SKILL_AGENTS_BUDGET", f"AGENTS.md has {n_agents} lines (budget: 200)", "AGENTS.md"))

    for base_rel in (".claude/skills", "skills"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            rel_dir = f"{base_rel}/{entry.name}"
            skill_md = entry / "SKILL.md"
            rel_file = f"{rel_dir}/SKILL.md"
            if not skill_md.is_file():
                errors.append(_item("SKILL_MISSING", f"missing SKILL.md in {rel_dir}", rel_file))
                continue
            text = _read_text(skill_md).replace("\r\n", "\n")
            n_lines = len(text.splitlines())
            if n_lines > 300:
                errors.append(_item("SKILL_BUDGET", f"{rel_file} has {n_lines} lines (budget: 300)", rel_file))
            fields, fm_err = _parse_skill_frontmatter(text)
            if fm_err is not None:
                errors.append(_item("SKILL_FRONTMATTER", f"{rel_file}: {fm_err}", rel_file))
                continue
            name = fields.get("name", "")
            desc = fields.get("description", "")
            if name != entry.name or not _SKILL_NAME_RE.match(name):
                errors.append(
                    _item("SKILL_NAME", f"{rel_file}: name '{name}' must equal directory name and match ^[a-z0-9][a-z0-9-]{{0,63}}$", rel_file)
                )
            if len(desc) < 30 or "use when" not in desc.lower():
                errors.append(
                    _item("SKILL_DESCRIPTION", f"{rel_file}: description must be >= 30 chars and state when to use it ('Use when ...')", rel_file)
                )
    return errors


def audit(repo_root: str | os.PathLike) -> dict:
    sys.dont_write_bytecode = True
    root = pathlib.Path(os.fspath(repo_root))

    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    project: dict[str, Any] | None = None
    mod_name: str | None = None

    try:
        project, py_errs = _check_pyproject(root)
        errors.extend(py_errs)
    except Exception as exc:
        errors.append(_item("PYPROJECT_INVALID", f"pyproject check failed: {exc}", "pyproject.toml"))

    if project is not None:
        try:
            se_errs, mod_name = _check_script_entry(root, project)
            errors.extend(se_errs)
        except Exception as exc:
            errors.append(_item("SCRIPT_ENTRY_MISSING", f"script entry check failed: {exc}", "pyproject.toml"))

    for fn in (
        lambda: _check_syntax(root, mod_name),
        lambda: _check_lazy_import(root),
        lambda: _check_links(root),
        lambda: _check_readme_flags(root),
        lambda: _check_extras(root, project) if project is not None else [],
        lambda: _check_privacy(root),
        lambda: _check_onnx_no_transformers(root),
        lambda: _check_skills(root),
    ):
        try:
            errors.extend(fn())
        except (Exception, SystemExit):
            continue

    try:
        warnings.extend(_check_placeholders(root))
    except Exception:
        pass

    def _key(item: dict[str, str]) -> tuple[str, str, str]:
        return (item["code"], item["path"], item["message"])

    unique_errors = {(_key(e)): e for e in errors if isinstance(e, dict) and all(k in e for k in ("code", "message", "path"))}
    unique_warnings = {(_key(w)): w for w in warnings if isinstance(w, dict) and all(k in w for k in ("code", "message", "path"))}
    sorted_errors = [unique_errors[k] for k in sorted(unique_errors)]
    sorted_warnings = [unique_warnings[k] for k in sorted(unique_warnings)]
    return {"ok": len(sorted_errors) == 0, "errors": sorted_errors, "warnings": sorted_warnings}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 1:
        print("usage: audit_release.py <repo_root>", file=sys.stderr)
        return 2
    repo_root = args[0]
    if not os.path.isdir(repo_root):
        print(f"error: repo_root is not an existing directory: {repo_root}", file=sys.stderr)
        return 2
    res = audit(repo_root)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
