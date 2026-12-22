"""Long-context NLL evaluation by position bucket for a LoopMoE checkpoint.

Loads a checkpoint with optional YaRN / attention-temperature overrides and
computes per-token cross-entropy on data/longctx/val.jsonl (docs of 9000 ids)
up to --max-seq tokens, reporting NLL and perplexity per position bucket.

Example:
  python scripts/longctx_eval.py --checkpoint checkpoints/s10_grpo1/step_0010.pt \
      --max-seq 8192 --yarn-factor 8.0 --label yarn8 --out reports_s10/long_yarn8.json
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "s10_grpo1" / "step_0010.pt"))
    ap.add_argument("--val", default=str(ROOT / "data" / "longctx" / "val.jsonl"))
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--n-docs", type=int, default=16)
    ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--orig-len", type=int, default=1024)
    ap.add_argument("--mscale", type=float, default=0.0)
    ap.add_argument("--attn-temp-scale", type=float, default=1.0)
    ap.add_argument("--attn-temp-dynamic", type=float, default=0.0)
    ap.add_argument("--label", default="long")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    docs = load_val_docs(args.val, n=args.n_docs)
    overrides = {
        "max_seq_len": args.max_seq,
        "rope_yarn_factor": args.yarn_factor,
        "rope_yarn_orig_len": args.orig_len,
        "rope_yarn_mscale": args.mscale,
        "attn_temp_scale": args.attn_temp_scale,
        "attn_temp_dynamic": args.attn_temp_dynamic,
    }
    model, _state = load_for_long(args.checkpoint, overrides, device=args.device)
    res = eval_long(model, docs, max_seq=args.max_seq, device=args.device)
    res.update({"label": args.label, "checkpoint": args.checkpoint, "overrides": overrides,
                "n_docs": len(docs), "max_seq": args.max_seq})
    print(f"[{args.label}] nll={res['nll']:.4f} ppl={res['ppl']:.2f} tokens={res['tokens']}", flush=True)
    for k, v in res["buckets"].items():
        print(f"   {k:>9s}: nll={v['nll']:.4f} ppl={v['ppl']:.2f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
