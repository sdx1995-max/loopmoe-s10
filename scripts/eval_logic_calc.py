"""Agent-mode evaluation of logic_mod / logic_bool / logic_truth tool routing.

Runs the full Agent (tools enabled, guided decoding) on held-out synthetic
tasks and reports per-category accuracy, tool-call counts and failures.

Usage: python scripts/eval_logic_calc.py --checkpoint <ckpt> --label X --out reports_s10/eval_logic_X.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer  # noqa: E402
from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.synthetic import logic_gen  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def gold_answer(cat: str, resp: str) -> str:
    if cat == "logic_truth":
        m = re.search(r"Answer:\s*([01]+)", resp)
    else:
        m = re.search(r"####\s*(-?[0-9]+)", resp)
    return m.group(1) if m else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="logic")
    ap.add_argument("--out", default="")
    ap.add_argument("--per-cat", type=int, default=15)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=555111)
    ap.add_argument("--lora", default=None, help="LoRA adapter to activate (or 'none')")
    ap.add_argument("--tot", type=int, default=0, help=">1: Tree-of-Thoughts samples with execution verifier")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, state = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora is not None and hasattr(model, "set_lora"):
        model.set_lora(None if args.lora == "none" else args.lora)
    model.eval()
    rng = random.Random(args.seed)
    cats = ["logic_mod", "logic_bool", "logic_truth"]
    diffs = ["easy", "medium", "hard"]
    out = {}
    tot_ok = tot_n = tot_tools = 0
    for cat in cats:
        ok = n = calls = 0
        fails = []
        for i in range(args.per_cat):
            task = logic_gen.generate(cat, diffs[i % 3], rng)
            gold = gold_answer(cat, task["response"])
            cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True, temperature=0.0,
                              seed=args.seed + i, tot_samples=args.tot, tot_temperature=0.7)
            agent = Agent(model, tok, cfg)
            tr = agent.run(task["instruction"])
            pred = str(tr.get("answer", ""))
            good = exact_match(pred, gold) or pred.strip() == gold.strip()
            n += 1
            ok += int(good)
            calls += len(tr.get("tool_calls") or [])
            if not good and len(fails) < 5:
                fails.append({"instr": task["instruction"][:140], "gold": gold, "pred": pred[:60],
                              "tools": tr.get("tool_calls"), "final": str(tr.get("final_text", ""))[:140]})
        out[cat] = {"ok": ok, "n": n, "acc": ok / max(1, n), "tool_calls": calls, "fails": fails}
        tot_ok += ok; tot_n += n; tot_tools += calls
        print(f"[{args.label}] {cat:12s} {ok}/{n} ({ok / max(1, n):.0%}) tool_calls={calls}", flush=True)
        for f in fails[:2]:
            print(f"    FAIL: {f['instr'][:80]!r} gold={f['gold']} pred={f['pred']!r} tools={str(f['tools'])[:90]}", flush=True)
    out["overall"] = {"ok": tot_ok, "n": tot_n, "acc": tot_ok / max(1, tot_n), "tool_calls": tot_tools}
    print(f"[{args.label}] OVERALL {tot_ok}/{tot_n} = {tot_ok / max(1, tot_n):.1%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "checkpoint": args.checkpoint, **out}, indent=1))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
