"""Merge pairs of e20 routed experts into the 10-expert base (exact concat sum).

Default source is ``checkpoints/soup_e20/latest.pt`` (best e20 checkpoint: EMA
soup of sft + star_r1 + star_r2).  Each new expert concatenates two 1024-wide
old experts into one 2048-wide expert whose output is exactly ``y_a + y_b``;
router rows are the pair mean (see ``loopmoe.expand.merge_experts_state``).

New expert order follows the s10 allocation table::

    idx 0 E10 + E9    1 E3 + E12   2 E17 + E18   3 E5 + E15   4 E6 + E2
        5 E1 + E11   6 E13 + E14  7 E7 + E16    8 E19 + E8   9 E0 + E4

Writes a warm-start checkpoint (model_config + model) loadable by
``train_pretrain.py --init-ckpt`` and ``run_eval.py --checkpoint``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import read_checkpoint  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.expand import merge_experts_state, save_warm_start_checkpoint  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402

DEFAULT_NAMES = ["E10", "E3", "E17", "E5", "E6", "E1", "E13", "E7", "E19", "E0"]
DEFAULT_PAIRS = [(10, 9), (3, 12), (17, 18), (5, 15), (6, 2), (1, 11), (13, 14), (7, 16), (19, 8), (0, 4)]


def parse_pairs(text: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(":", 1)
        out.append((int(a), int(b)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "checkpoints" / "soup_e20" / "latest.pt"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "pretrain_s10" / "init_merge.pt"))
    ap.add_argument("--preset", default="main_run_e10_base")
    ap.add_argument("--pairs", default="", help="new-order partner pairs a:b,a:b,... (default: s10 table)")
    ap.add_argument("--router-mode", choices=["mean", "sum"], default="mean")
    ap.add_argument("--w-down-scale", type=float, default=1.0,
                    help="scale the concatenated w_down of merged experts (e.g. 0.5 to keep output magnitude)")
    args = ap.parse_args(argv)

    target_cfg = getattr(ModelConfig, args.preset)()
    pairs = parse_pairs(args.pairs) if args.pairs.strip() else list(DEFAULT_PAIRS)
    names = DEFAULT_NAMES if pairs == DEFAULT_PAIRS else [f"new{i}" for i in range(len(pairs))]
    state = read_checkpoint(args.src, map_location="cpu")
    src_cfg = ModelConfig.from_dict(state["model_config"])
    print(f"[merge] src {args.src}: {src_cfg.n_experts} experts x d_ff {src_cfg.d_ff} top-{src_cfg.top_k}")
    print(f"[merge] target {args.preset}: {target_cfg.n_experts} experts widths={target_cfg.routed_widths()} "
          f"top-{target_cfg.top_k} shared={target_cfg.shared_width()} width_aware_aux={target_cfg.width_aware_aux}")

    merged_sd = merge_experts_state(state, target_cfg, pairs, router_mode=args.router_mode,
                                    w_down_scale=args.w_down_scale)
    model = LoopMoE(target_cfg)
    model.load_state_dict(merged_sd)
    total = sum(p.numel() for p in model.parameters())
    active = model.num_active_parameters()
    print(f"[merge] merged model: {total / 1e6:.2f}M total params, ~{active / 1e6:.2f}M active/token")
    for i, (a, b) in enumerate(pairs):
        nm = names[i] if i < len(names) else f"new{i}"
        print(f"[merge]   new expert {i:2d} ({nm:4s}) = E{a} + E{b}")
    save_warm_start_checkpoint(
        args.out, target_cfg, merged_sd,
        meta={"operation": "merge_experts", "src": str(args.src),
              "pairs": [list(p) for p in pairs], "names": names, "router_mode": args.router_mode,
              "w_down_scale": args.w_down_scale},
    )
    meta_out = Path(args.out).with_suffix(".json")
    meta_out.write_text(json.dumps({
        "src": str(args.src), "out": args.out, "preset": args.preset,
        "pairs": [list(p) for p in pairs], "names": names, "router_mode": args.router_mode,
        "params_total": total, "params_active_approx": active,
        "config": target_cfg.to_dict(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[merge] wrote {args.out} (+ {meta_out.name})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
