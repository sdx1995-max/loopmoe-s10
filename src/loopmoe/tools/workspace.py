"""Workspace tools for multi-file projects inside the agent loop.

  WRITE_FILE(path, code)   create/overwrite a file under the workspace root
  READ_SYMBOL(path, name)  read only the named function/class (source + docstring)
  REPO_MAP()               AST scan: files, classes, function signatures, docstrings
  RUN_TESTS()              run pytest (fallback unittest) on the whole workspace

The workspace root is ``$LOOPMOE_WORKSPACE`` or ``<repo>/workspace``; paths are
confined to it (no absolute paths, no ``..`` escape).
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MAX_FILE_BYTES = 200_000
MAX_OUTPUT = 1500


def _root() -> Path:
    root = Path(os.environ.get("LOOPMOE_WORKSPACE", str(Path(__file__).resolve().parents[3] / "workspace")))
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _safe_path(path_str: str) -> Path:
    p = str(path_str or "").strip().strip("\"'")
    if not p:
        raise ValueError("empty path")
    rel = Path(p)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"path must be relative inside the workspace: {p!r}")
    root = _root()
    full = (root / rel).resolve()
    if root != full and root not in full.parents:
        raise ValueError(f"path escapes workspace: {p!r}")
    return full


def _split_arg(arg: str, n: int = 2) -> List[str]:
    parts = str(arg or "").split(",", n - 1)
    if len(parts) < n:
        raise ValueError(f"expected {n} comma-separated arguments")
    return [p.strip() for p in parts]


def write_file(arg: str) -> str:
    try:
        path_s, code = _split_arg(arg, 2)
        code = code.strip()
        if len(code) >= 2 and code[0] == code[-1] and code[0] in "\"'":
            code = code[1:-1]
        full = _safe_path(path_s)
        if len(code.encode("utf-8")) > MAX_FILE_BYTES:
            return "ERROR: file too large"
        # allow escaped newlines written as literal \n
        if "\\n" in code and "\n" not in code:
            code = code.replace("\\n", "\n")
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(code + ("\n" if not code.endswith("\n") else ""), encoding="utf-8")
        rel = full.relative_to(_root()).as_posix()
        return f"Wrote {rel} ({len(code)} bytes, {code.count(chr(10)) + 1} lines)"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def _func_sig(node) -> str:
    args = [a.arg for a in getattr(node.args, "posonlyargs", []) + list(node.args.args)]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    if node.args.kwonlyargs:
        args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    return f"{node.name}({', '.join(args)})"


def read_symbol(arg: str) -> str:
    try:
        path_s, name = _split_arg(arg, 2)
        full = _safe_path(path_s)
        if not full.exists():
            return f"ERROR: file not found: {path_s}"
        src = full.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                seg = ast.get_source_segment(src, node) or ""
                return seg[:MAX_OUTPUT]
        return f"ERROR: symbol {name!r} not found in {path_s}"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def _first_doc(node) -> str:
    d = ast.get_docstring(node) or ""
    return d.strip().splitlines()[0][:80] if d.strip() else ""


def repo_map(arg: str = "") -> str:
    try:
        root = _root()
        lines: List[str] = []
        files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts and not p.name.startswith("."))
        for f in files[:80]:
            rel = f.relative_to(root).as_posix()
            try:
                tree = ast.parse(f.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError as exc:
                lines.append(f"{rel}: SYNTAX ERROR {exc.msg}")
                continue
            entries: List[str] = []
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    doc = _first_doc(node)
                    entries.append(f"class {node.name}" + (f'  # "{doc}"' if doc else ""))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = _first_doc(node)
                    entries.append(f"def {_func_sig(node)}" + (f'  # "{doc}"' if doc else ""))
            lines.append(f"{rel} ({len(f.read_text(encoding='utf-8', errors='ignore').splitlines())} lines)")
            lines.extend("  " + e for e in entries)
        if not lines:
            return "Workspace is empty."
        return "\n".join(lines)[:MAX_OUTPUT]
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def run_tests(arg: str = "") -> str:
    try:
        root = _root()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"],
                cwd=str(root), capture_output=True, text=True, timeout=120, env=env,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            tail = "\n".join(out.strip().splitlines()[-8:])
            if proc.returncode == 0:
                return ("PASSED:\n" + tail)[:MAX_OUTPUT]
            return ("FAILED:\n" + tail)[:MAX_OUTPUT]
        except subprocess.TimeoutExpired:
            return "ERROR: tests timed out (120s)"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"
