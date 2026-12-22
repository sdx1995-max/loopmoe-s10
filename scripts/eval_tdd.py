"""Evaluate the TDD coding LoRA (tdd_code) on held-out coding tasks.

Success = the agent runs RUN_PY tests with observation OK (may auto-fix after an
AssertionError) AND the code in the final Answer passes hidden tests when
executed in the RUN_PY sandbox.

Usage: python scripts/eval_tdd.py --checkpoint <ckpt> --lora tdd_code --label X --out ...
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from loopmoe.agent import Agent, AgentConfig, _answer_span  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402

TASKS = [
    ("sum_even", "returns the sum of the even numbers in a list",
     "sum_even = lambda xs: sum(x for x in xs if x % 2 == 0)",
     ["assert sum_even([]) == 0", "assert sum_even([1, 2, 3, 4]) == 6", "assert sum_even([-2, 2]) == 0"]),
    ("is_palindrome", "returns True if a string reads the same forwards and backwards",
     "is_palindrome = lambda s: s == s[::-1]",
     ["assert is_palindrome('') == True", "assert is_palindrome('aba') == True", "assert is_palindrome('ab') == False"]),
    ("double_all", "returns a new list with every number doubled",
     "double_all = lambda xs: [2 * x for x in xs]",
     ["assert double_all([]) == []", "assert double_all([1, -2]) == [2, -4]", "assert double_all([0]) == [0]"]),
    ("min_or_zero", "returns the smallest number in a list, or 0 if the list is empty",
     "min_or_zero = lambda xs: min(xs) if xs else 0",
     ["assert min_or_zero([]) == 0", "assert min_or_zero([3, 1, 2]) == 1", "assert min_or_zero([-5]) == -5"]),
    ("count_words", "returns the number of space-separated words in a string",
     "count_words = lambda s: len(s.split())",
     ["assert count_words('') == 0", "assert count_words('a b c') == 3", "assert count_words('hello') == 1"]),
    ("abs_sum", "returns the sum of the absolute values of a list of numbers",
     "abs_sum = lambda xs: sum(abs(x) for x in xs)",
     ["assert abs_sum([]) == 0", "assert abs_sum([-1, 2, -3]) == 6"]),
    ("last_char", "returns the last character of a string, or an empty string if it is empty",
     "last_char = lambda s: s[-1] if s else ''",
     ["assert last_char('') == ''", "assert last_char('abc') == 'c'"]),
    ("cube", "returns x raised to the power 3",
     "cube = lambda x: x * x * x",
     ["assert cube(0) == 0", "assert cube(2) == 8", "assert cube(-3) == -27"]),
    ("average", "returns the average of a list of numbers, or 0 if the list is empty",
     "average = lambda xs: sum(xs) / len(xs) if xs else 0",
     ["assert average([]) == 0", "assert average([2, 4]) == 3", "assert average([1]) == 1"]),
    ("starts_with_a", "returns the words from a list that start with the letter a (case-insensitive)",
     "starts_with_a = lambda words: [w for w in words if w.lower().startswith('a')]",
     ["assert starts_with_a([]) == []", "assert starts_with_a(['apple', 'Banana', 'avocado']) == ['apple', 'avocado']"]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="tdd")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora is not None and hasattr(model, "set_lora"):
        model.set_lora(None if args.lora == "none" else args.lora)
    model.eval()
    rows = []
    ok_total = 0
    for i, (name, desc, good, asserts) in enumerate(TASKS):
        instr = f"Write a Python function `{name}` that {desc}. Include edge-case asserts and test it with RUN_PY."
        cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True, temperature=0.0, seed=500 + i)
        tr = Agent(model, tok, cfg).run(instr)
        tcs = tr.get("tool_calls") or []
        ran_ok = any(str(t.get("observation", "")).strip() == "OK" for t in tcs if t.get("tool") == "RUN_PY")
        final = tr.get("final_text", "")
        ans_code = _answer_span(final)
        hidden = "; ".join([ans_code] + asserts + ['print("OK")']) if ans_code else ""
        hid_obs = call_tool("RUN_PY", hidden) if hidden else "ERROR: empty answer"
        passed = (hid_obs == "OK")
        ok = bool(ran_ok and passed)
        ok_total += int(ok)
        rows.append({"name": name, "ok": ok, "ran_ok": ran_ok, "hidden_ok": passed, "hidden_obs": str(hid_obs)[:80],
                     "tool_calls": len(tcs), "answer_code": ans_code[:160],
                     "tools": [f"{t.get('tool')}:{str(t.get('arg'))[:60]} -> {str(t.get('observation'))[:30]}" for t in tcs]})
        print(f"[{args.label}] {name:15s} {'OK' if ok else 'FAIL'} ran_ok={ran_ok} hidden={passed} calls={len(tcs)}", flush=True)
    print(f"[{args.label}] TDD OVERALL {ok_total}/{len(TASKS)} = {ok_total / len(TASKS):.0%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "checkpoint": args.checkpoint,
                                              "ok": ok_total, "n": len(TASKS), "rows": rows}, indent=1))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
