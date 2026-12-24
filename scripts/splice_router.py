"""Splice only the MoE router weights from the SFT2 base into a math checkpoint.

Used to test whether restoring the router (undoing router drift) recovers
official 360 while keeping some math gains from the trained experts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "checkpoints" / "s10_ntk_contpretrain_500m_sft2" / "latest.pt"))
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    base_model, _ = load_model(args.base, device="cpu", use_ema=True)
    base_routers = {}
    for i, blk in enumerate(base_model.blocks):
        base_routers[f"blocks.{i}.moe.router.weight"] = blk.moe.router.weight.detach().cpu().clone()

    state = torch.load(args.src, map_location="cpu", weights_only=False)
    if "model" not in state or "model_config" not in state:
        raise SystemExit(f"{args.src} is not a LoopMoE checkpoint")
    model = dict(state["model"])
    out = {k: state[k] for k in (
        "version", "kind", "step", "epoch", "step_in_epoch", "tokens_seen", "examples_seen",
        "total_steps", "model_config", "sft_config", "trackers") if k in state}
    out["model"] = model
    diffs = {}
    for name, bw in base_routers.items():
        if name not in model:
            raise SystemExit(f"router key missing in source: {name}")
        if tuple(model[name].shape) != tuple(bw.shape):
            raise SystemExit(f"shape mismatch for {name}: {model[name].shape} vs {bw.shape}")
        diffs[name] = float((model[name].float() - bw.float()).abs().max())
        model[name] = bw.to(dtype=model[name].dtype).clone()
    out["ema"] = None
    out["surgery"] = {
        "operation": "restore_router_from_sft2_base",
        "base": args.base,
        "src": args.src,
        "router_diffs_before": diffs,
        "non_router_tensors_untouched": len(model) - len(base_routers),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    torch.save(out, tmp)
    tmp.replace(out_path)
    print(f"[splice] {args.src} -> {args.out} | router diffs before: "
          + ", ".join(f"{k}={v:.5f}" for k, v in diffs.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
