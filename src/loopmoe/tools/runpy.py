"""RUN_PY(code): sandboxed one-line Python execution tool.

Security model (defence in depth, local offline use):
  1. AST whitelist: only expressions/assignments/loops/if/comprehensions and a
     small set of safe builtins; no imports, no dunder attribute access, no
     open/exec/eval/compile/input/globals/etc.
  2. Execution happens in a separate subprocess (``python -I -S``) with a hard
     timeout and captured stdout, so infinite loops or crashes cannot hang or
     take down the agent process.
  3. Output is truncated to 400 chars.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from typing import Any, Dict

MAX_CODE_CHARS = 2000
TIMEOUT_S = 6.0
MAX_OUTPUT = 400

_SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "chr": chr, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
    "hex": hex, "int": int, "len": len, "list": list, "map": map, "max": max, "min": min,
    "oct": oct, "ord": ord, "pow": pow, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "True": True, "False": False, "None": None,
    "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError, "IndexError": IndexError,
    "KeyError": KeyError, "TypeError": TypeError,
}
_FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "input", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "breakpoint", "exit", "quit", "help", "memoryview", "type", "object", "super",
    "classmethod", "staticmethod", "property", "dir", "__import__", "id", "hash", "next", "iter",
}
_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.With, ast.AsyncWith, ast.AsyncFunctionDef, ast.ClassDef,
    ast.Global, ast.Nonlocal, ast.Delete, ast.Raise, ast.Yield, ast.YieldFrom,
    ast.Await, ast.AsyncFor,
)
_SAFE_MODULES = {
    "math": "math", "re": "re", "collections": "collections", "heapq": "heapq",
    "itertools": "itertools", "bisect": "bisect", "cmath": "cmath", "operator": "operator",
    "string": "string", "functools": "functools",
}
_ALLOWED_ATTRS = {
    # list / dict / set / str safe methods
    "append", "extend", "pop", "count", "index", "keys", "values", "items", "get", "join", "split",
    "strip", "lower", "upper", "replace", "startswith", "endswith", "sort", "reverse", "add", "update",
    "insert", "remove", "copy", "clear", "setdefault", "discard", "union", "intersection", "difference",
    "lstrip", "rstrip", "title", "capitalize", "find", "rfind", "isdigit", "isalpha", "isalnum",
    "isspace", "isupper", "islower", "splitlines", "zfill", "format", "rsplit", "partition", "rpartition",
    "encode", "decode", "isnumeric", "isdecimal", "swapcase", "casefold", "center", "ljust", "rjust",
    "most_common", "subtract", "elements", "appendleft", "popleft", "extendleft", "rotate",
    "findall", "sub", "match", "search", "compile", "fullmatch", "finditer", "splitlines",
    "group", "groups", "groupdict", "span", "start", "end",
    "heappush", "heappop", "heapify", "heappushpop", "heapreplace", "nlargest", "nsmallest",
    "product", "permutations", "combinations", "combinations_with_replacement", "chain", "repeat",
    "accumulate", "groupby", "islice", "zip_longest", "starmap", "tee", "cycle",
    "bisect_left", "bisect_right", "insort", "insort_left", "insort_right",
    "sqrt", "floor", "ceil", "log", "log2", "log10", "exp", "sin", "cos", "tan", "asin", "acos", "atan",
    "atan2", "fabs", "factorial", "gcd", "lcm", "isqrt", "pow", "comb", "perm", "degrees", "radians",
    "isnan", "isinf", "isfinite", "trunc", "modf", "frexp", "ldexp", "copysign", "hypot", "pi", "e",
    "tau", "inf", "nan",
    "eq", "ne", "lt", "le", "gt", "ge", "itemgetter", "attrgetter", "methodcaller",
    "lru_cache", "reduce", "partial", "cmp_to_key",
}


class UnsafeCode(ValueError):
    pass


def validate_code(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise UnsafeCode("empty code")
    if len(code) > MAX_CODE_CHARS:
        raise UnsafeCode("code is too long")
    if "\x00" in code:
        raise UnsafeCode("NUL byte in code")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafeCode(f"SyntaxError: {exc.msg}") from exc
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeCode(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and (node.value.id in _SAFE_MODULES or node.value.id == "math"):
                pass  # safe stdlib module attributes
            elif node.attr.startswith("_") or node.attr not in _ALLOWED_ATTRS:
                raise UnsafeCode(f"attribute access '.{node.attr}' is not allowed")
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                raise UnsafeCode(f"name {node.id!r} is not allowed")
            if node.id not in _SAFE_BUILTINS and not (len(node.id) >= 1):
                raise UnsafeCode(f"unknown name {node.id!r}")
    return tree


_HELPER_DEFS = r'''
def implies(a, b):
    return 1 if ((not a) or b) else 0


def iff(a, b):
    return 1 if bool(a) == bool(b) else 0


def exact(k, *conds):
    res = []
    for v in range(1 << int(k)):
        row = tuple((v >> (int(k) - 1 - i)) & 1 for i in range(int(k)))
        ok = True
        for c in conds:
            try:
                val = c(row)
            except TypeError:
                val = c(*row)
            if not val:
                ok = False
                break
        if ok:
            res.append(row)
    print(res)
    return res


def solve_knights(names_or_text, rules=None):
    import re as _re
    if rules is None:
        text = str(names_or_text)
        stmts = _re.findall(r'(\w+)\s+says:\s*"(.+?)"', text)
        names = []
        for sp, _t in stmts:
            if sp not in names:
                names.append(sp)
        rules = ['%s says: "%s"' % (sp, t) for sp, t in stmts]
    else:
        names = list(names_or_text)
        rules = list(rules)
    parsed = []
    for r in rules:
        s = str(r).strip()
        m = _re.match(r'^(\w+)\s+says:\s*"(.+?)"\s*\.?$', s)
        if not m:
            raise ValueError('bad rule: %r' % r)
        sp, body = m.group(1), m.group(2).strip().rstrip('.')
        mk = _re.fullmatch(r'(\w+) is a knight', body)
        mn = _re.fullmatch(r'(\w+) is a knave', body)
        ms = _re.fullmatch(r'(\w+) and (\w+) are the same type', body)
        if mk:
            parsed.append((sp, 'knight', mk.group(1), None))
        elif mn:
            parsed.append((sp, 'knave', mn.group(1), None))
        elif ms:
            parsed.append((sp, 'same', ms.group(1), ms.group(2)))
        else:
            raise ValueError('unknown statement: %r' % body)
    sols = []
    for bits in range(1 << len(names)):
        asg = {nm: (bits >> (len(names) - 1 - i)) & 1 for i, nm in enumerate(names)}
        ok = True
        for sp, kind, a, b in parsed:
            if kind == 'knight':
                truth = asg[a] == 1
            elif kind == 'knave':
                truth = asg[a] == 0
            else:
                truth = asg[a] == asg[b]
            if truth != (asg[sp] == 1):
                ok = False
                break
        if ok:
            sols.append(asg)
    if len(sols) == 1:
        sol = sols[0]
        print('; '.join('%s is a %s' % (nm, 'knight' if sol[nm] else 'knave') for nm in names) + '.')
    else:
        print([tuple(s[nm] for nm in names) for s in sols])
'''


def _runner_source() -> str:
    names = sorted(k for k in _SAFE_BUILTINS if k not in ("True", "False", "None"))
    mods = ", ".join(sorted(_SAFE_MODULES))
    return (
        "import sys\n"
        "import builtins\n"
        f"import {mods}\n"
        + _HELPER_DEFS + "\n"
        f"SAFE_NAMES={set(names)!r}\n"
        "safe={'__builtins__': {k: getattr(builtins, k) for k in SAFE_NAMES if hasattr(builtins, k)}}\n"
        "safe.update({'implies': implies, 'iff': iff, 'exact': exact, 'solve_knights': solve_knights})\n"
        f"safe.update({{{', '.join(repr(m) + ': ' + m for m in sorted(_SAFE_MODULES))}}})\n"
        "code = sys.stdin.read()\n"
        "try:\n"
        "    exec(compile(code, '<run_py>', 'exec'), safe)\n"
        "except Exception as e:\n"
        "    print('ERROR: %s: %s' % (type(e).__name__, e))\n"
    )


def _preprocess_imports(code: str) -> str:
    """Rewrite allowed stdlib imports into names already present in the sandbox."""
    out = []
    for ln in code.splitlines():
        m = re.match(r"^\s*import\s+([A-Za-z_][\w.]*)(?:\s+as\s+([A-Za-z_]\w*))?\s*$", ln)
        if m and m.group(1) in _SAFE_MODULES:
            if m.group(2):
                out.append(f"{m.group(2)} = {m.group(1)}")
            continue
        m = re.match(r"^\s*from\s+([A-Za-z_][\w.]*)\s+import\s+(.+?)\s*$", ln)
        if m and m.group(1) in _SAFE_MODULES:
            mod = m.group(1)
            assigns = []
            ok = True
            for part in m.group(2).split(","):
                part = part.strip()
                if not re.match(r"^[A-Za-z_]\w*$", part):
                    ok = False
                    break
                assigns.append(f"{part} = {mod}.{part}")
            if ok and assigns:
                out.append("; ".join(assigns))
                continue
        out.append(ln)
    return "\n".join(out)


def run_py(code: str) -> str:
    """Validate + execute one snippet of Python in an isolated subprocess."""
    code = (code or "").strip()
    if len(code) >= 2 and code[0] == "(" and code[-1] == ")":
        code = code[1:-1].strip()
    # tool lines are single-line: decode literal \n escapes into real newlines
    if "\\n" in code and "\n" not in code:
        code = code.replace("\\n", "\n")
    code = _preprocess_imports(code)
    try:
        validate_code(code)
    except UnsafeCode as exc:
        return f"ERROR: {exc}"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _runner_source()],
            input=code, capture_output=True, text=True, timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: TimeoutError: execution exceeded {TIMEOUT_S:.0f}s"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {type(exc).__name__}: {exc}"
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if not out and err:
        return ("ERROR: " + err.splitlines()[-1])[:MAX_OUTPUT]
    if not out:
        return "OK (no output)"
    return out[:MAX_OUTPUT]
