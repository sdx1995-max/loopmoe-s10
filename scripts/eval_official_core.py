"""Evaluate a LoopMoE checkpoint on the official synthetic 360-task benchmark."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.eval import EVAL_SEED, build_eval_bank, generate_texts  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "eval_official_500m.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    model.eval()
    if hasattr(model, "set_lora"):
        model.set_lora(None)
    bank = build_eval_bank(tok, domains=None, tasks_per_bucket=24, seed=EVAL_SEED)
    tasks = []
    groups = {}
    for dom, bmap in bank.items():
        for b, ts in bmap.items():
            for t in ts:
                tasks.append(t)
                groups.setdefault((dom, t.category), []).append(t)
    t0 = time.time()
    gens = generate_texts(model, tok, [t.prompt for t in tasks], max_new_tokens=512, batch_size=24, temperature=0.0)
    ok = 0
    cat = {}
    for t, g in zip(tasks, gens):
        if g.get("truncated") and not g.get("ids"):
            continue
        good = exact_match(extract_answer(g["text"]), t.answer)
        ok += int(good)
        k = f"{t.category}"
        cat.setdefault(k, [0, 0])
        cat[k][0] += int(good)
        cat[k][1] += 1
    out = {"checkpoint": args.checkpoint, "ok": ok, "n": len(tasks), "acc": ok / max(1, len(tasks)),
           "elapsed_s": round(time.time() - t0, 1),
           "categories": {k: {"ok": v[0], "n": v[1]} for k, v in sorted(cat.items())}}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[official] {ok}/{len(tasks)} = {ok / max(1, len(tasks)):.4f} ({out['elapsed_s']}s) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
