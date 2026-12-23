"""Verify that a weights-only release checkpoint gives identical logits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--loras", nargs="*", default=[None])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    prompts = [
        "What is the remainder when 41 is divided by 2?",
        "An object with 3 apples gets 4 more. How many apples?",
        "False and not True and True and False is",
        "Write a Python function that returns the sum of a list.",
    ]
    ids = [tok.encode(p) for p in prompts]
    T = max(len(x) for x in ids)
    x = torch.full((len(ids), T), tok.eos_id, dtype=torch.long, device=args.device)
    for i, row in enumerate(ids):
        x[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=args.device)
    src_model, _ = load_model(args.src, device=args.device, use_ema=True)
    rel_model, _ = load_model(args.release, device=args.device, use_ema=True)
    worst = 0.0
    for lora in args.loras:
        lora_name = None if lora in (None, "none", "None") else lora
        if hasattr(src_model, "set_lora"):
            src_model.set_lora(lora_name)
        if hasattr(rel_model, "set_lora"):
            rel_model.set_lora(lora_name)
        with torch.no_grad():
            a = src_model(x, return_logits=True)[0]
            b = rel_model(x, return_logits=True)[0]
        diff = (a.float() - b.float()).abs().max().item()
        worst = max(worst, diff)
        print(f"[verify] lora={lora_name}: max|logit diff|={diff:.3e}", flush=True)
    print(f"[verify] worst={worst:.3e}", flush=True)
    return 0 if worst == 0.0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
