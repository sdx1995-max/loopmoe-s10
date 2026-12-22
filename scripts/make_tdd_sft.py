"""Generate test-driven coding SFT examples for LoRA tdd_code.

Each scenario asks to write a Python function; the target flow is:
  1. TOOL: RUN_PY(<one-line function + 3-5 assert edge-case tests + print("OK")>)
  2. OBSERVATION: OK (or ERROR: AssertionError -> fix the code and rerun)
  3. Answer: <final function definition>

Output: data/sft/tdd_code_sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loopmoe.tools import call_tool  # noqa: E402


def _families():
    """(name, description, good_lambda, asserts, buggy_lambda or None)."""
    return [
        ("square_sum", "returns the sum of the squares of a list of numbers",
         "square_sum = lambda xs: sum(x * x for x in xs)",
         ["assert square_sum([]) == 0", "assert square_sum([1, 2, 3]) == 14", "assert square_sum([-2, 2]) == 8"],
         "square_sum = lambda xs: sum(x * x for x in xs[1:])"),
        ("is_prime", "returns True if n is a prime number and False otherwise",
         "is_prime = lambda n: n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))",
         ["assert is_prime(1) == False", "assert is_prime(2) == True", "assert is_prime(9) == False", "assert is_prime(17) == True"],
         "is_prime = lambda n: n > 1 and all(n % d for d in range(2, n))  # slow but ok\n"),
        ("count_vowels", "returns the number of vowels in a string",
         "count_vowels = lambda s: sum(1 for c in s.lower() if c in 'aeiou')",
         ["assert count_vowels('') == 0", "assert count_vowels('Hello') == 2", "assert count_vowels('AEIOU') == 5"],
         "count_vowels = lambda s: sum(1 for c in s if c in 'aeiou')"),
        ("reverse_words", "reverses the order of words in a sentence",
         "reverse_words = lambda s: ' '.join(reversed(s.split()))",
         ["assert reverse_words('') == ''", "assert reverse_words('hello world') == 'world hello'", "assert reverse_words('a') == 'a'"],
         "reverse_words = lambda s: ' '.join(reversed(s.split(' ')))"),
        ("factorial", "returns n! for n >= 0 (with 0! = 1)",
         "factorial = lambda n: 1 if n <= 1 else n * factorial(n - 1)",
         ["assert factorial(0) == 1", "assert factorial(1) == 1", "assert factorial(5) == 120"],
         "factorial = lambda n: 1 if n == 0 else n * factorial(n - 1) if n > 0 else 0"),
        ("max_or_zero", "returns the largest number in a list, or 0 if the list is empty",
         "max_or_zero = lambda xs: max(xs) if xs else 0",
         ["assert max_or_zero([]) == 0", "assert max_or_zero([-5, -2]) == -2", "assert max_or_zero([3, 9, 2]) == 9"],
         "max_or_zero = lambda xs: max(xs)"),
        ("remove_dups", "removes duplicates from a list while keeping the original order",
         "remove_dups = lambda xs: [x for i, x in enumerate(xs) if x not in xs[:i]]",
         ["assert remove_dups([]) == []", "assert remove_dups([1, 2, 1, 3, 2]) == [1, 2, 3]", "assert remove_dups(['a', 'a']) == ['a']"],
         "remove_dups = lambda xs: list(set(xs))"),
        ("second_largest", "returns the second largest distinct number in a list, or None if there is none",
         "second_largest = lambda xs: sorted(set(xs))[-2] if len(set(xs)) > 1 else None",
         ["assert second_largest([1, 3, 2]) == 2", "assert second_largest([5]) is None", "assert second_largest([4, 4, 1]) == 1"],
         "second_largest = lambda xs: sorted(xs)[-2]"),
        ("gcd", "returns the greatest common divisor of two positive integers",
         "gcd = lambda a, b: b if a % b == 0 else gcd(b, a % b)",
         ["assert gcd(12, 18) == 6", "assert gcd(7, 13) == 1", "assert gcd(10, 10) == 10"],
         "gcd = lambda a, b: b if a % b == 0 else gcd(a, b - 1)"),
        ("fib", "returns the n-th Fibonacci number with fib(0) = 0 and fib(1) = 1",
         "fib = lambda n: n if n < 2 else fib(n - 1) + fib(n - 2)",
         ["assert fib(0) == 0", "assert fib(1) == 1", "assert fib(7) == 13"],
         "fib = lambda n: n if n < 2 else fib(n - 1) + fib(n - 3)"),
        ("clamp", "clamps x to the range [lo, hi]",
         "clamp = lambda x, lo, hi: max(lo, min(x, hi))",
         ["assert clamp(-5, 0, 10) == 0", "assert clamp(15, 0, 10) == 10", "assert clamp(5, 0, 10) == 5"],
         "clamp = lambda x, lo, hi: min(x, hi)"),
        ("distinct_words", "returns the number of distinct words (case-insensitive) in a list",
         "distinct_words = lambda words: len(set(w.lower() for w in words))",
         ["assert distinct_words([]) == 0", "assert distinct_words(['A', 'a', 'b']) == 2", "assert distinct_words(['x']) == 1"],
         "distinct_words = lambda words: len(set(words))"),
    ]


INSTR_TMPLS = [
    "Write a Python function `{name}` that {desc}. Include edge-case asserts and test it with RUN_PY.",
    "Implement `{name}` in Python: {desc}. Test edge cases with asserts.",
    "Create a Python function `{name}` that {desc}. Add unit tests for edge cases and run them.",
    "Write and test a Python function `{name}`: {desc}. Use asserts for empty and negative inputs.",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "tdd_code_sft.jsonl"))
    ap.add_argument("--scenarios", type=int, default=90)
    ap.add_argument("--seed", type=int, default=2727)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    fams = _families()
    examples = []
    made = 0
    i = 0
    while made < args.scenarios:
        name, desc, good, asserts, buggy = fams[i % len(fams)]
        i += 1
        # vary: shuffle assert order / pick 3 asserts / occasional extra edge assert
        a = list(asserts)
        if rng.random() < 0.5:
            rng.shuffle(a)
        a = a[: rng.choice([3, len(a)])]
        tmpl = rng.choice(INSTR_TMPLS)
        instr = tmpl.format(name=name, desc=desc).replace("\n", " ").strip()
        good_code = "; ".join([good] + a + ['print("OK")'])
        obs_good = call_tool("RUN_PY", good_code)
        if obs_good != "OK":
            continue
        do_fix = (buggy is not None) and (rng.random() < 0.45)
        if do_fix:
            buggy_code = "; ".join([buggy.strip()] + a + ['print("OK")'])
            obs_bad = call_tool("RUN_PY", buggy_code)
            if not obs_bad.startswith("ERROR"):
                do_fix = False
        if do_fix:
            call_bad = f"TOOL: RUN_PY({buggy_code})"
            call_good = f"TOOL: RUN_PY({good_code})"
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call_bad,
                             "category": "tdd_buggy_first", "domain": "code", "source": "tdd_first"})
            examples.append({"instruction": instr, "prompt_kind": "tools",
                             "context": f"{call_bad}\nOBSERVATION: {obs_bad}", "response": call_good,
                             "category": "tdd_fix_retry", "domain": "code", "source": "tdd_fix"})
            examples.append({"instruction": instr, "prompt_kind": "tools",
                             "context": f"{call_bad}\nOBSERVATION: {obs_bad}\n{call_good}\nOBSERVATION: OK",
                             "response": f"Answer: {good}", "category": "tdd_final", "domain": "code",
                             "source": "tdd_final"})
        else:
            call_good = f"TOOL: RUN_PY({good_code})"
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call_good,
                             "category": "tdd_test", "domain": "code", "source": "tdd_test"})
            examples.append({"instruction": instr, "prompt_kind": "tools",
                             "context": f"{call_good}\nOBSERVATION: OK", "response": f"Answer: {good}",
                             "category": "tdd_final", "domain": "code", "source": "tdd_final"})
        made += 1
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[tdd-sft] scenarios={made} examples={len(examples)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
