"""Expand the s10 10-expert model to 20 routed experts (mirror clones).

Each new expert 10+i clones old expert i (same width) with a small noise on
the inherited weights; router rows 10..19 are the donor rows plus small noise.
Top-2 routing and the shared expert are unchanged, so active compute per token
stays the same; only total parameters (and VRAM for them) grow.

Output: warm-start checkpoint (model_config + model) loadable by
``train_pretrain.py --init-ckpt`` / ``s10_stage.py --init`` / ``run_eval.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.expand import expand_model_state, save_warm_start_checkpoint  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "checkpoints" / "pretrain_s10" / "latest.pt"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "pretrain_s20" / "init_expand.pt"))
    ap.add_argument("--expert-noise", type=float, default=0.002)
    ap.add_argument("--router-noise", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    model, state = load_model(args.src, device="cpu", use_ema=True)
    base_cfg = model.cfg
    old_w = base_cfg.routed_widths()
    e0 = base_cfg.n_experts
    raw = base_cfg.to_dict()
    raw["n_experts"] = 2 * e0
    raw["expert_d_ff"] = tuple(list(old_w) * 2)
    raw["shared_d_ff"] = base_cfg.shared_width()
    raw["width_aware_aux"] = True
    target_cfg = ModelConfig.from_dict(raw)
    src_state = {"model_config": base_cfg.to_dict(), "model": model.state_dict()}
    new_sd = expand_model_state(
        src_state, target_cfg, donors=list(range(e0)),
        expert_noise=args.expert_noise, router_noise=args.router_noise, seed=args.seed,
    )
    m2 = LoopMoE(target_cfg)
    m2.load_state_dict(new_sd)
    total = sum(p.numel() for p in m2.parameters())
    active = m2.num_active_parameters()
    print(f"[expand] src {args.src}: {e0} experts widths={old_w}")
    print(f"[expand] target: {target_cfg.n_experts} experts widths={target_cfg.routed_widths()} top-{target_cfg.top_k}")
    print(f"[expand] model: {total/1e6:.2f}M total params, ~{active/1e6:.2f}M active/token")
    save_warm_start_checkpoint(
        args.out, target_cfg, new_sd,
        meta={"operation": "expand_s10_to_s20", "src": args.src, "expert_noise": args.expert_noise,
              "router_noise": args.router_noise, "seed": args.seed},
    )
    meta_out = Path(args.out).with_suffix(".json")
    meta_out.write_text(json.dumps({
        "src": args.src, "out": args.out, "experts": target_cfg.n_experts,
        "widths": list(target_cfg.routed_widths()), "params_total": total,
        "params_active_approx": active, "config": target_cfg.to_dict(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[expand] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
