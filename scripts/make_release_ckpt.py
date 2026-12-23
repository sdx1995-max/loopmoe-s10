"""Create compact weights-only release checkpoints (EMA shadow baked in).

The training checkpoints contain optimizer state and an EMA shadow copy, which
makes them ~2.3 GB for the core model.  GitHub Releases cap assets at 2 GiB per
file, so the release copy bakes the EMA shadow into ``state["model"]`` (exactly
what ``load_model(..., use_ema=True)`` does) and drops optimizer/EMA/RNG state.

Verify equivalence with ``scripts/verify_release_ckpt.py`` before publishing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
KEEP_KEYS = (
    "version",
    "kind",
    "step",
    "epoch",
    "step_in_epoch",
    "tokens_seen",
    "examples_seen",
    "total_steps",
    "model_config",
    "sft_config",
)


def make_release_state(src: str | Path) -> tuple[dict, int, int]:
    state = torch.load(src, map_location="cpu", weights_only=False)
    if "model" not in state or "model_config" not in state:
        raise ValueError(f"{src} is not a LoopMoE checkpoint")
    original = state["model"]
    tied_groups: dict[int, list[str]] = {}
    for name, tensor in original.items():
        if hasattr(tensor, "untyped_storage"):
            ptr = tensor.untyped_storage().data_ptr()
            if ptr:
                tied_groups.setdefault(ptr, []).append(name)
    model = {k: v.clone() for k, v in original.items()}
    ema = state.get("ema") or {}
    shadow = ema.get("shadow", ema) if isinstance(ema, dict) else {}
    baked = 0
    for name, tensor in shadow.items():
        if name in model and hasattr(tensor, "to"):
            model[name] = tensor.to(dtype=model[name].dtype).clone()
            baked += 1
    # Tied weights (e.g. token_emb.weight / lm_head.weight) must carry the same
    # baked value: load_state_dict would otherwise let the un-shadowed alias win.
    for names in tied_groups.values():
        if len(names) < 2:
            continue
        baked_members = [n for n in names if n in shadow and n in model]
        if baked_members:
            value = model[baked_members[0]]
            for n in names:
                model[n] = value.clone()
    out = {k: state[k] for k in KEEP_KEYS if k in state}
    out["model"] = model
    out["release_note"] = {
        "ema_baked": baked,
        "source_name": Path(src).name,
        "format": "weights-only release checkpoint (no optimizer/EMA shadow/RNG)",
    }
    return out, baked, len(model)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    state, baked, total = make_release_state(args.src)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[release-ckpt] {args.src} -> {args.out}: {len(state['model'])} tensors, "
        f"ema_baked={baked}/{total}, {size_mb:.1f} MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
