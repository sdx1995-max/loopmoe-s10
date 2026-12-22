"""Generate multi-file project SFT examples for LoRA lora_architect.

Each scenario follows the strict flow:
  1. WRITE_FILE("spec.json", <interface contracts>)
  2. WRITE_FILE("tests/test_<mod>.py", <pytest tests>)
  3. RUN_TESTS()  -> FAILED (implementation missing)
  4. WRITE_FILE("pkg/<mod>.py", <implementation>)   (bottom-up: leaf modules first)
  5. RUN_TESTS()  -> PASSED
  6. Answer: short summary

Code strings are single-line with literal \\n escapes (the WRITE_FILE tool
decodes them).  Output: data/sft/architect_sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loopmoe.tools import call_tool  # noqa: E402

PROJECTS = [
    {
        "name": "stringkit",
        "module": "pkg/strings.py",
        "desc": "a Python package with helpers count_vowels(s), is_palindrome(s) and tests",
        "spec": '{"module": "pkg/strings.py", "functions": {"count_vowels": "count_vowels(s: str) -> int", "is_palindrome": "is_palindrome(s: str) -> bool"}}',
        "tests": ("from pkg.strings import count_vowels, is_palindrome\\n\\n"
                  "def test_vowels():\\n    assert count_vowels('Hello') == 2\\n    assert count_vowels('') == 0\\n\\n"
                  "def test_pal():\\n    assert is_palindrome('aba')\\n    assert not is_palindrome('ab')\\n"),
        "impl": ("def count_vowels(s):\\n    return sum(1 for c in s.lower() if c in 'aeiou')\\n\\n"
                 "def is_palindrome(s):\\n    return s == s[::-1]\\n"),
        "answer": "Built pkg/strings.py and tests/test_strings.py; RUN_TESTS passed.",
    },
    {
        "name": "mathkit",
        "module": "pkg/mathx.py",
        "desc": "a Python package with helpers add(a, b), mul(a, b) and tests",
        "spec": '{"module": "pkg/mathx.py", "functions": {"add": "add(a, b) -> int", "mul": "mul(a, b) -> int"}}',
        "tests": ("from pkg.mathx import add, mul\\n\\n"
                  "def test_add():\\n    assert add(2, 3) == 5\\n\\n"
                  "def test_mul():\\n    assert mul(2, 3) == 6\\n"),
        "impl": "def add(a, b):\\n    return a + b\\n\\ndef mul(a, b):\\n    return a * b\\n",
        "answer": "Built pkg/mathx.py and tests/test_mathx.py; RUN_TESTS passed.",
    },
    {
        "name": "listkit",
        "module": "pkg/lists.py",
        "desc": "a Python package with helpers max_or_zero(xs), double_all(xs) and tests",
        "spec": '{"module": "pkg/lists.py", "functions": {"max_or_zero": "max_or_zero(xs: list) -> int", "double_all": "double_all(xs: list) -> list"}}',
        "tests": ("from pkg.lists import max_or_zero, double_all\\n\\n"
                  "def test_max():\\n    assert max_or_zero([]) == 0\\n    assert max_or_zero([1, 5, 2]) == 5\\n\\n"
                  "def test_double():\\n    assert double_all([1, -2]) == [2, -4]\\n"),
        "impl": "def max_or_zero(xs):\\n    return max(xs) if xs else 0\\n\\ndef double_all(xs):\\n    return [2 * x for x in xs]\\n",
        "answer": "Built pkg/lists.py and tests/test_lists.py; RUN_TESTS passed.",
    },
    {
        "name": "statskit",
        "module": "pkg/stats.py",
        "desc": "a Python package with helpers mean(xs), clamp(x, lo, hi) and tests",
        "spec": '{"module": "pkg/stats.py", "functions": {"mean": "mean(xs: list) -> float", "clamp": "clamp(x, lo, hi) -> int"}}',
        "tests": ("from pkg.stats import mean, clamp\\n\\n"
                  "def test_mean():\\n    assert mean([2, 4]) == 3\\n    assert mean([]) == 0\\n\\n"
                  "def test_clamp():\\n    assert clamp(-5, 0, 10) == 0\\n    assert clamp(15, 0, 10) == 10\\n"),
        "impl": "def mean(xs):\\n    return sum(xs) / len(xs) if xs else 0\\n\\ndef clamp(x, lo, hi):\\n    return max(lo, min(x, hi))\\n",
        "answer": "Built pkg/stats.py and tests/test_stats.py; RUN_TESTS passed.",
    },
    {
        "name": "numkit",
        "module": "pkg/num.py",
        "desc": "a Python package with helpers is_prime(n), fib(n) and tests",
        "spec": '{"module": "pkg/num.py", "functions": {"is_prime": "is_prime(n: int) -> bool", "fib": "fib(n: int) -> int"}}',
        "tests": ("from pkg.num import is_prime, fib\\n\\n"
                  "def test_prime():\\n    assert is_prime(2)\\n    assert not is_prime(9)\\n\\n"
                  "def test_fib():\\n    assert fib(0) == 0\\n    assert fib(7) == 13\\n"),
        "impl": ("def is_prime(n):\\n    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))\\n\\n"
                 "def fib(n):\\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\\n"),
        "answer": "Built pkg/num.py and tests/test_num.py; RUN_TESTS passed.",
    },
]

TMPLS = [
    "Build {desc}. Follow the flow: first write spec.json with the interface contracts, then the tests, run RUN_TESTS, then implement the module and run RUN_TESTS again.",
    "Create a small multi-file Python project: {desc}. Start with spec.json, write tests first, run RUN_TESTS after every file.",
]


def _short(obs: str) -> str:
    s = str(obs).strip().splitlines()
    if not s:
        return str(obs)[:80]
    return " | ".join(x.strip() for x in s[:2])[:160]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "architect_sft.jsonl"))
    ap.add_argument("--scenarios", type=int, default=35)
    ap.add_argument("--replay", type=int, default=120)
    ap.add_argument("--seed", type=int, default=4343)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    examples = []
    made = 0
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["LOOPMOE_WORKSPACE"] = tmp
        for si in range(args.scenarios):
            proj = PROJECTS[si % len(PROJECTS)]
            for f in Path(tmp).rglob("*"):
                if f.is_file():
                    f.unlink()
            mod_path = proj["module"]
            test_path = f"tests/test_{proj['name']}.py"
            instr = TMPLS[si % len(TMPLS)].format(desc=proj["desc"]).replace("\n", " ").strip()
            steps = [
                ("spec.json", proj["spec"]),
                (test_path, proj["tests"]),
            ]
            ctx = ""
            ok = True
            for path_s, code in steps:
                call = f'TOOL: WRITE_FILE({path_s}, "{code}")'
                obs = call_tool("WRITE_FILE", f'{path_s}, "{code}"')
                if obs.startswith("ERROR"):
                    ok = False; break
                examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx, "response": call,
                                 "category": "arch_write", "domain": "code", "source": "architect_write"})
                ctx = (ctx + "\n" if ctx else "") + f"{call}\nOBSERVATION: {_short(obs)}"
            if not ok:
                continue
            # run tests -> FAILED
            call_t = "TOOL: RUN_TESTS()"
            obs_fail = call_tool("RUN_TESTS", "")
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx, "response": call_t,
                             "category": "arch_tests_fail", "domain": "code", "source": "architect_tests1"})
            ctx = (ctx + "\n" if ctx else "") + f"{call_t}\nOBSERVATION: {_short(obs_fail)}"
            # write impl
            call_i = f'TOOL: WRITE_FILE({mod_path}, "{proj["impl"]}")'
            obs_i = call_tool("WRITE_FILE", f'{mod_path}, "{proj["impl"]}"')
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx, "response": call_i,
                             "category": "arch_write_impl", "domain": "code", "source": "architect_write"})
            ctx = (ctx + "\n" if ctx else "") + f"{call_i}\nOBSERVATION: {_short(obs_i)}"
            # run tests -> PASSED
            obs_pass = call_tool("RUN_TESTS", "")
            if not str(obs_pass).startswith("PASSED"):
                continue
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx, "response": call_t,
                             "category": "arch_tests_pass", "domain": "code", "source": "architect_tests2"})
            ctx = (ctx + "\n" if ctx else "") + f"{call_t}\nOBSERVATION: {_short(obs_pass)}"
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx,
                             "response": f"Answer: {proj['answer']}",
                             "category": "arch_final", "domain": "code", "source": "architect_final"})
            made += 1
    if args.replay:
        p = ROOT / "data" / "sft" / "tdd_code_sft.jsonl"
        if p.exists():
            rep = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            rng.shuffle(rep)
            examples.extend(rep[: args.replay])
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[architect-sft] scenarios={made} examples={len(examples)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
