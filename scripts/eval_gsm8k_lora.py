"""Evaluate a GSM8K LoRA adapter on the 40-task stress subset (seed 2027).

Usage: python scripts/eval_gsm8k_lora.py --checkpoint <ckpt> --lora gsm8k --label X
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
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.adaptive import exact_match  # noqa: E402
from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.dispatcher import RouteDecision  # noqa: E402
from loopmoe.eval import numeric_match  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def gold_gsm8k(ans: str) -> str:
    m = re.search(r"####\s*([\-0-9.,]+)", str(ans))
    return m.group(1).replace(",", "").strip() if m else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lora", default="gsm8k")
    ap.add_argument("--label", default="gsm8k")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--self-consistency", type=int, default=0)
    ap.add_argument("--tot", type=int, default=0)
    ap.add_argument("--max-tool-steps", type=int, default=3)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora not in ("none", None) and hasattr(model, "set_lora"):
        model.set_lora(args.lora)
    model.eval()
    d = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "test.parquet")).read().to_pydict()
    idx = list(range(len(d["question"])))
    rng.shuffle(idx)
    rows = []
    ok = 0
    for k, i in enumerate(idx[: args.n]):
        q = str(d["question"][i]).strip().replace("\n", " ")
        gold = gold_gsm8k(d["answer"][i])
        use_tools = (not args.plain) and args.self_consistency <= 0
        cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=use_tools, guided=True, temperature=0.0,
                          self_consistency=args.self_consistency, consistency_temperature=0.7,
                          tot_samples=args.tot, tot_temperature=0.7, max_tool_steps=args.max_tool_steps,
                          seed=300 + k)
        tr = Agent(model, tok, cfg).run(q)
        pred = str(tr.get("answer", ""))
        good = numeric_match(pred, gold) or exact_match(pred, gold)
        ok += int(good)
        tcs = tr.get("tool_calls") or []
        rows.append({"i": i, "ok": good, "gold": gold, "pred": pred[:60], "tool_calls": len(tcs),
                     "tools": [f"{t.get('tool')}:{str(t.get('arg'))[:60]} -> {str(t.get('observation'))[:30]}" for t in tcs[:2]]})
        print(f"[{args.label}] {k + 1}/{args.n} {'OK' if good else 'FAIL'} gold={gold} pred={pred[:40]!r} calls={len(tcs)}", flush=True)
    print(f"[{args.label}] GSM8K {ok}/{args.n} = {ok / args.n:.1%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "ok": ok, "n": args.n, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
