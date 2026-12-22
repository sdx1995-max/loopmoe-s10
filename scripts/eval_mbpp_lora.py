"""Evaluate an MBPP LoRA adapter on the 30-task stress subset (seed 2027).

Usage: python scripts/eval_mbpp_lora.py --checkpoint <ckpt> --lora mbpp_code --label X
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402
from scripts.stress_eval import extract_code  # noqa: E402


def mbpp_ids(n: int, seed: int = 2027):
    rng = random.Random(seed)
    rng.shuffle(list(range(1319)))
    for _ in range(4):
        rng.shuffle(list(range(250)))
    ids = list(range(257))
    rng.shuffle(ids)
    return ids[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lora", default="mbpp_code")
    ap.add_argument("--label", default="mbpp")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora not in ("none", None) and hasattr(model, "set_lora"):
        model.set_lora(args.lora)
    model.eval()
    d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / "mbpp_sanitized_test.parquet")).read().to_pydict()
    rows = []
    ok = 0
    for k, i in enumerate(mbpp_ids(args.n, args.seed)):
        prompt = str(d["prompt"][i]).strip()
        tests = list(d["test_list"][i] or [])
        imports = list(d["test_imports"][i] or [])
        instr = f"Write Python code to solve this task:\n{prompt}"
        if tests:
            instr += f"\nExample test:\n{tests[0]}"
        cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True, temperature=0.0, seed=700 + k)
        tr = Agent(model, tok, cfg).run(instr)
        code = extract_code(str(tr.get("final_text", "")) or str(tr.get("answer", "")))
        obs = "ERROR: no code"
        if code:
            run_code = code + "\n" + "\n".join(imports) + "\n" + "\n".join(tests) + '\nprint("OK")'
            obs = call_tool("RUN_PY", run_code)
        good = str(obs).strip() == "OK"
        ok += int(good)
        tcs = tr.get("tool_calls") or []
        rows.append({"i": i, "ok": good, "obs": str(obs)[:80], "tool_calls": len(tcs),
                     "code": code[:160], "pred": str(tr.get("answer", ""))[:80]})
        print(f"[{args.label}] {k + 1}/{args.n} {'OK' if good else 'FAIL'} calls={len(tcs)} obs={str(obs)[:50]!r}", flush=True)
    print(f"[{args.label}] MBPP {ok}/{args.n} = {ok / args.n:.1%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "ok": ok, "n": args.n, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
