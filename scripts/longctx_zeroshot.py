"""Zero-shot long-context comparison of RoPE/temperature scaling variants.

Runs NLL evaluation at 8192 tokens on data/longctx/val.jsonl for a list of
config variants using the same base checkpoint (no training).

Usage: python scripts/longctx_zeroshot.py [--checkpoint ...] [--n-docs 12]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from loopmoe.longctx import eval_long, load_for_long, load_val_docs  # noqa: E402

VARIANTS = [
    ("base_no_scaling", {"rope_yarn_factor": 1.0}),
    ("yarn8_auto", {"rope_yarn_factor": 8.0}),
    ("yarn8_mscale1", {"rope_yarn_factor": 8.0, "rope_yarn_mscale": 1.0}),
    ("yarn8_temp085", {"rope_yarn_factor": 8.0, "attn_temp_scale": 0.85}),
    ("yarn8_temp115", {"rope_yarn_factor": 8.0, "attn_temp_scale": 1.15}),
    ("yarn8_dyn01", {"rope_yarn_factor": 8.0, "attn_temp_dynamic": 0.1}),
    ("yarn4_auto", {"rope_yarn_factor": 4.0}),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "s10_grpo1" / "step_0010.pt"))
    ap.add_argument("--val", default=str(ROOT / "data" / "longctx" / "val.jsonl"))
    ap.add_argument("--n-docs", type=int, default=12)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "longctx_zeroshot.json"))
    args = ap.parse_args()
    docs = load_val_docs(args.val, n=args.n_docs)
    out = {}
    for label, ov in VARIANTS:
        overrides = {"max_seq_len": args.max_seq}
        overrides.update(ov)
        model, _ = load_for_long(args.checkpoint, overrides, device="cuda")
        res = eval_long(model, docs, max_seq=args.max_seq, device="cuda")
        del model
        torch.cuda.empty_cache()
        out[label] = res
        b = res["buckets"]
        print(f"{label:16s} nll={res['nll']:.4f} | 0-1k:{b.get('0-1024', b.get('0-512', {})).get('nll', 0):.3f} "
              f"1-2k:{b.get('1024-2048', {}).get('nll', 0):.3f} 2-4k:{b.get('2048-4096', b.get('3072-4096', {})).get('nll', 0):.3f} "
              f"4-8k:{b.get('4096-8192', b.get('6144-8192', {})).get('nll', 0):.3f}", flush=True)
        Path(args.out).write_text(json.dumps({"checkpoint": args.checkpoint, "n_docs": args.n_docs, "variants": out}, indent=1))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
