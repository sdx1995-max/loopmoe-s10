"""Agent-mode evaluation of RUN_PY: logic_knights brute force, Python output
prediction and multi-hop error recovery.

Usage: python scripts/eval_runpy.py --checkpoint <ckpt> [--lora run_py_multihop] --label X --out ...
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

from loopmoe.adaptive import exact_match, extract_answer, normalize_answer  # noqa: E402
from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.synthetic import logic_gen  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402


def _score(pred: str, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not p or not g:
        return False
    return p == g or exact_match(pred, gold)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="runpy")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=919191)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--tot", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora is not None and hasattr(model, "set_lora"):
        model.set_lora(None if args.lora == "none" else args.lora)
    model.eval()
    rng = random.Random(args.seed)
    diffs = ["easy", "medium", "hard"]

    def run_agent(instr: str, idx: int):
        cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True, temperature=0.0,
                          seed=args.seed + idx, tot_samples=args.tot, tot_temperature=0.7)
        tr = Agent(model, tok, cfg).run(instr)
        return tr

    out = {}
    # 1) logic_knights (12 tasks)
    ok = n = calls = hops_used = 0
    fails = []
    for i in range(12):
        task = logic_gen.generate("logic_knights", diffs[i % 3], rng)
        gold = re.search(r"Answer:\s*(.+)$", task["response"], re.MULTILINE).group(1).strip()
        tr = run_agent(task["instruction"], i)
        pred = str(tr.get("answer", ""))
        good = _score(pred, gold)
        n += 1; ok += int(good)
        tcs = tr.get("tool_calls") or []
        calls += len(tcs); hops_used += max(0, len(tcs) - 1)
        if not good and len(fails) < 3:
            fails.append({"instr": task["instruction"][:100], "gold": gold, "pred": pred[:80],
                          "tools": [str(t.get("tool")) + ":" + str(t.get("arg"))[:70] + " -> " + str(t.get("observation"))[:50] for t in tcs],
                          "final": str(tr.get("final_text", ""))[:100]})
    out["logic_knights"] = {"ok": ok, "n": n, "acc": ok / n, "tool_calls": calls, "fails": fails}
    print(f"[{args.label}] logic_knights {ok}/{n} ({ok / n:.0%}) tool_calls={calls}", flush=True)
    for f in fails[:2]:
        print("    FAIL:", f["instr"][:80], "| gold:", f["gold"][:50], "| pred:", repr(f["pred"][:50]), "| tools:", f["tools"][:2], flush=True)

    # 2) python output prediction (10 tasks)
    ok = n = calls = 0
    fails = []
    for i in range(10):
        k = rng.randint(4, 15)
        code = f"x = [i*i for i in range({k})]; print(sum(x))"
        gold = call_tool("RUN_PY", code)
        instr = f"What is the output of this Python program?\n```python\n{code}\n```".replace("\n", " ")
        tr = run_agent(instr, 100 + i)
        pred = str(tr.get("answer", ""))
        good = _score(pred, gold)
        n += 1; ok += int(good)
        tcs = tr.get("tool_calls") or []; calls += len(tcs)
        if not good and len(fails) < 3:
            fails.append({"instr": instr[:80], "gold": gold, "pred": pred[:60], "tools": [str(t.get("arg"))[:60] + " -> " + str(t.get("observation"))[:40] for t in tcs]})
    out["py_output"] = {"ok": ok, "n": n, "acc": ok / n, "tool_calls": calls, "fails": fails}
    print(f"[{args.label}] py_output {ok}/{n} ({ok / n:.0%}) tool_calls={calls}", flush=True)
    for f in fails[:2]:
        print("    FAIL:", f["gold"], repr(f["pred"]), f["tools"][:2], flush=True)

    # 3) error recovery (8 arithmetic tasks)
    ok = n = calls = 0
    fails = []
    for i in range(8):
        a = rng.randint(6, 30)
        q = f"Compute the sum of squares from 1 to {a}."
        gold = str(sum(x * x for x in range(1, a + 1)))
        tr = run_agent(q, 200 + i)
        pred = str(tr.get("answer", ""))
        good = _score(pred, gold)
        n += 1; ok += int(good)
        tcs = tr.get("tool_calls") or []; calls += len(tcs)
        if not good and len(fails) < 3:
            fails.append({"q": q, "gold": gold, "pred": pred[:60], "tools": [str(t.get("arg"))[:60] + " -> " + str(t.get("observation"))[:40] for t in tcs]})
    out["error_recovery"] = {"ok": ok, "n": n, "acc": ok / n, "tool_calls": calls, "fails": fails}
    print(f"[{args.label}] error_recovery {ok}/{n} ({ok / n:.0%}) tool_calls={calls}", flush=True)
    tot_ok = sum(out[k]["ok"] for k in ("logic_knights", "py_output", "error_recovery"))
    tot_n = sum(out[k]["n"] for k in ("logic_knights", "py_output", "error_recovery"))
    out["overall"] = {"ok": tot_ok, "n": tot_n, "acc": tot_ok / max(1, tot_n)}
    print(f"[{args.label}] OVERALL {tot_ok}/{tot_n} = {tot_ok / max(1, tot_n):.1%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "checkpoint": args.checkpoint, **out}, indent=1))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
