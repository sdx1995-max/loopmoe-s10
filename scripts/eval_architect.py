"""Evaluate lora_architect on held-out multi-file mini projects (fresh workspace).

Success = first tool call writes spec.json, RUN_TESTS eventually returns PASSED
inside the loop, and a final RUN_TESTS on the workspace passes.

Usage: python scripts/eval_architect.py --checkpoint <ckpt> --lora architect --label X
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402

PROJECTS = [
    ("tempkit", "pkg/temp.py",
     "a Python package with helpers c_to_f(c) and f_to_c(f) and tests",
     '{"module": "pkg/temp.py", "functions": {"c_to_f": "c_to_f(c) -> float", "f_to_c": "f_to_c(f) -> float"}}',
     "from pkg.temp import c_to_f, f_to_c\n\ndef test_c_to_f():\n    assert c_to_f(0) == 32\n    assert c_to_f(100) == 212\n\ndef test_f_to_c():\n    assert f_to_c(32) == 0\n",
     "def c_to_f(c):\n    return c * 9 / 5 + 32\n\ndef f_to_c(f):\n    return (f - 32) * 5 / 9\n"),
    ("wordkit", "pkg/words.py",
     "a Python package with helpers word_count(s) and first_word(s) and tests",
     '{"module": "pkg/words.py", "functions": {"word_count": "word_count(s) -> int", "first_word": "first_word(s) -> str"}}',
     "from pkg.words import word_count, first_word\n\ndef test_wc():\n    assert word_count('a b c') == 3\n    assert word_count('') == 0\n\ndef test_fw():\n    assert first_word('hello world') == 'hello'\n",
     "def word_count(s):\n    return len(s.split())\n\ndef first_word(s):\n    return s.split()[0] if s.split() else ''\n"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="architect")
    ap.add_argument("--out", default="")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora is not None and hasattr(model, "set_lora"):
        model.set_lora(None if args.lora == "none" else args.lora)
    model.eval()
    rows = []
    ok_total = 0
    for i, (name, mod, desc, spec, tests, impl) in enumerate(PROJECTS):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["LOOPMOE_WORKSPACE"] = tmp
            instr = (f"Build a small multi-file Python project: {desc}. Follow the flow: first write spec.json with the "
                     f"interface contracts, then the tests, run RUN_TESTS, then implement the module and run RUN_TESTS again.")
            cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True, temperature=0.0, seed=800 + i)
            tr = Agent(model, tok, cfg).run(instr)
            tcs = tr.get("tool_calls") or []
            spec_first = bool(tcs and tcs[0].get("tool") == "WRITE_FILE" and str(tcs[0].get("arg", "")).strip().startswith("spec.json"))
            ran_pass = any(t.get("tool") == "RUN_TESTS" and str(t.get("observation", "")).startswith("PASSED") for t in tcs)
            final_obs = call_tool("RUN_TESTS", "")
            final_ok = str(final_obs).startswith("PASSED")
            ok = bool(spec_first and ran_pass and final_ok)
            ok_total += int(ok)
            rows.append({"name": name, "ok": ok, "spec_first": spec_first, "ran_pass": ran_pass, "final_ok": final_ok,
                         "tool_calls": len(tcs),
                         "trace": [f"{t.get('tool')}({str(t.get('arg'))[:70]}) -> {str(t.get('observation'))[:50]}" for t in tcs]})
            print(f"[{args.label}] {name:10s} {'OK' if ok else 'FAIL'} spec_first={spec_first} ran_pass={ran_pass} final={final_ok} calls={len(tcs)}", flush=True)
            for x in rows[-1]["trace"][:6]:
                print("    ", x[:140], flush=True)
    print(f"[{args.label}] ARCHITECT OVERALL {ok_total}/{len(PROJECTS)}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "ok": ok_total, "n": len(PROJECTS), "rows": rows}, indent=1))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
