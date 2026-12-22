"""Single-line `def` code SFT data (easier for the 144M model to emit).

Reuses families from make_synth_code_sft (converted to one-line defs where the
body is a single return) + extra one-line families + MBPP train tasks whose
canonical solution is a single return statement.

Output: data/sft/code_oneline_sft.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pyarrow.parquet as pq  # noqa: E402

from loopmoe.tools import call_tool  # noqa: E402
from make_synth_code_sft import FAMILIES, _esc  # noqa: E402


def _to_oneline(code: str):
    lines = [ln for ln in code.split("\n") if ln.strip()]
    if len(lines) == 2 and lines[1].strip().startswith("return "):
        return lines[0].rstrip() + " " + lines[1].strip()
    return None


def _extra_families(rng):
    """One-line families (name, desc, code, tests)."""
    out = []
    out.append(("remove_duplicates", "remove duplicates from a list while keeping the original order",
                "def remove_duplicates(nums): return [x for i, x in enumerate(nums) if x not in nums[:i]]",
                ["assert remove_duplicates([1, 2, 2, 3]) == [1, 2, 3]", "assert remove_duplicates([]) == []",
                 "assert remove_duplicates([5, 5, 5]) == [5]"]))
    out.append(("factorial", "return the factorial of a non-negative integer",
                "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
                ["assert factorial(0) == 1", "assert factorial(1) == 1", "assert factorial(5) == 120"]))
    out.append(("is_prime", "return True if a number is prime and False otherwise",
                "def is_prime(n): return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))",
                ["assert is_prime(2) == True", "assert is_prime(9) == False", "assert is_prime(17) == True"]))
    out.append(("fib", "return the n-th Fibonacci number",
                "def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)",
                ["assert fib(0) == 0", "assert fib(1) == 1", "assert fib(7) == 13"]))
    out.append(("gcd", "return the greatest common divisor of two integers",
                "def gcd(a, b): return a if b == 0 else gcd(b, a % b)",
                ["assert gcd(12, 18) == 6", "assert gcd(7, 13) == 1", "assert gcd(0, 5) == 5"]))
    out.append(("merge_dicts", "merge two dictionaries by summing the values of common keys",
                "def merge_dicts(d1, d2): return {k: d1.get(k, 0) + d2.get(k, 0) for k in set(d1) | set(d2)}",
                ["assert merge_dicts({'a': 1, 'b': 2}, {'b': 3, 'c': 4}) == {'a': 1, 'b': 5, 'c': 4}",
                 "assert merge_dicts({}, {'x': 1}) == {'x': 1}"]))
    out.append(("word_freq", "count the frequency of each word in a list and return a dictionary",
                "def word_freq(words): return {w: words.count(w) for w in set(words)}",
                ["assert word_freq(['a', 'b', 'a']) == {'a': 2, 'b': 1}", "assert word_freq([]) == {}"]))
    out.append(("rotate_left", "rotate a list to the left by a given number of positions",
                "def rotate_left(nums, k): return nums[k % len(nums):] + nums[:k % len(nums)] if nums else []",
                ["assert rotate_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]", "assert rotate_left([], 3) == []"]))
    out.append(("list_intersection", "return the common elements of two lists without duplicates",
                "def list_intersection(a, b): return [x for i, x in enumerate(a) if x in b and x not in a[:i]]",
                ["assert list_intersection([1, 2, 3], [2, 3, 4]) == [2, 3]", "assert list_intersection([], [1]) == []"]))
    out.append(("count_words", "count the number of words in a string",
                "def count_words(s): return len(s.split())",
                ["assert count_words('a b c') == 3", "assert count_words('') == 0"]))
    out.append(("is_even", "return True if a number is even and False otherwise",
                "def is_even(n): return n % 2 == 0",
                ["assert is_even(4) == True", "assert is_even(7) == False"]))
    out.append(("sum_list", "return the sum of all numbers in a list",
                "def sum_list(nums): return sum(nums)",
                ["assert sum_list([1, 2, 3]) == 6", "assert sum_list([]) == 0"]))
    out.append(("max_list", "return the largest number in a list",
                "def max_list(nums): return max(nums)",
                ["assert max_list([1, 5, 3]) == 5", "assert max_list([-2, -1]) == -1"]))
    out.append(("volume_prism", "find the volume of a triangular prism",
                "def volume_prism(l, b, h): return l * b * h / 2",
                ["assert volume_prism(10, 8, 6) == 240", "assert volume_prism(2, 3, 4) == 12"]))
    out.append(("area_circle", "return the area of a circle given its radius",
                "def area_circle(r): return 3.14159 * r * r",
                ["assert area_circle(1) == 3.14159", "assert area_circle(2) == 12.56636"]))
    return out


def _mbpp_oneline():
    rows = []
    for fn in ("mbpp_sanitized_train.parquet", "mbpp_sanitized_validation.parquet", "mbpp_sanitized_prompt.parquet"):
        d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / fn)).read().to_pydict()
        for i in range(len(d["prompt"])):
            rows.append({"id": int(d["task_id"][i]), "prompt": str(d["prompt"][i]).strip(), "code": str(d["code"][i]),
                         "tests": [str(x) for x in (d["test_list"][i] or [])],
                         "imports": [str(x) for x in (d["test_imports"][i] or [])]})
    for fn in ("mbpp_full_train.parquet", "mbpp_full_validation.parquet", "mbpp_full_prompt.parquet"):
        d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / fn)).read().to_pydict()
        for i in range(len(d["text"])):
            rows.append({"id": int(d["task_id"][i]), "prompt": str(d["text"][i]).strip(), "code": str(d["code"][i]),
                         "tests": [str(x) for x in (d["test_list"][i] or [])],
                         "imports": [], "setup": str(d["test_setup_code"][i] or "")})
    seen = set()
    out = []
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        if "\\" in r["code"] or not r["tests"]:
            continue
        try:
            tree = ast.parse(r["code"])
        except SyntaxError:
            continue
        fnodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(fnodes) != 1 or len(tree.body) != 1:
            continue
        f = fnodes[0]
        body = f.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
            continue
        try:
            ret = ast.unparse(body[0].value)
            args = ast.unparse(f.args)
            name = f.name
        except Exception:
            continue
        code = f"def {name}({args}): return {ret}"
        if "\n" in code or len(code) > 300:
            continue
        try:
            ns = {}
            exec(compile(code + "\n" + "\n".join(r["tests"]) + "\n", "<mbpp1>", "exec"), ns)  # noqa: S102
        except Exception:
            continue
        out.append((r["prompt"], code, r["tests"], r["imports"]))
    return out


def _emit(instr: str, code: str, tests: list[str], imports: list[str], out: list, source: str):
    full = code + "\n" + "\n".join(imports) + "\n" + "\n".join(tests) + '\nprint("OK")'
    if "\\" in full or len(full) > 1850:
        return False
    call = f"TOOL: RUN_PY({_esc(full)})"
    out.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                "category": "oneline_tool", "domain": "code", "source": source})
    out.append({"instruction": instr, "prompt_kind": "tools", "context": f"{call}\nOBSERVATION: OK",
                "response": f"Answer: {_esc(code)}", "category": "oneline_answer", "domain": "code", "source": source})
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=6000)
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "code_oneline_sft.jsonl"))
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    examples = []
    made = 0
    tried = 0
    while made < args.tasks and tried < args.tasks * 6:
        tried += 1
        fam = rng.choice(FAMILIES)
        try:
            name, desc, code, tests = fam(rng)
        except Exception:
            continue
        one = _to_oneline(code)
        if one is None:
            continue
        try:
            ns = {}
            exec(compile(one + "\n" + "\n".join(tests) + "\n", "<ol>", "exec"), ns)  # noqa: S102
        except Exception:
            continue
        instr = f"Write Python code to solve this task:\n{desc}\nExample test:\n{tests[0]}"
        if _emit(instr, one, tests, [], examples, "synth_oneline"):
            made += 1
    # extra one-line families with varied names
    extras = _extra_families(rng)
    while made < args.tasks:
        name, desc, code, tests = rng.choice(extras)
        # randomize name suffix to add variety
        alt = rng.choice(["", "_v2", "_list", "_simple", "_calc"]) if rng.random() < 0.3 else ""
        if alt:
            code = code.replace(f"def {name}(", f"def {name}{alt}(")
            tests = [t.replace(f"{name}(", f"{name}{alt}(") for t in tests]
        instr = f"Write Python code to solve this task:\n{desc}\nExample test:\n{tests[0]}"
        if _emit(instr, code, tests, [], examples, "synth_oneline_extra"):
            made += 1
    # MBPP train one-liners
    mb = _mbpp_oneline()
    mb_made = 0
    for prompt, code, tests, imports in mb:
        instr = f"Write Python code to solve this task:\n{prompt}\nExample test:\n{tests[0]}"
        if _emit(instr, code, tests, imports, examples, "mbpp_oneline"):
            mb_made += 1
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[oneline] synth_tasks={made} mbpp_oneline={mb_made} examples={len(examples)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
