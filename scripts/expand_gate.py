"""Expansion gate: verify a warm-start expansion before spending GPU hours.

On the real source checkpoint and a fixed batch of the continuation mixture it:
  1. ranks routed experts by gate share (the top ones become clone donors),
  2. measures CE(expanded) - CE(base) on the fixed batch,
  3. measures the gate share of every new expert,
  4. sweeps router-noise values so the noise level can be chosen on evidence.

Gate (exit code 0) requires, for the selected --router-noise:
  * ce_delta <= --max-ce-delta
  * every new expert gets at least --min-clone-frac of its donor's diluted half-share
    (a clone of a donor that had gate share ``s`` among E0 experts would get
    ``s * E0 / E1 / 2`` if the donor's traffic split evenly; requiring half of
    that means the clone is alive and taking real traffic, without demanding the
    router re-uniformize at step 0).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import model_from_state, read_checkpoint  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.data import PretrainData  # noqa: E402
from loopmoe.expand import expanded_model_from_state  # noqa: E402
from loopmoe.plan import INITIAL_DOMAIN_WEIGHTS  # noqa: E402

PRESETS = {
    "main_run_e20": ModelConfig.main_run_e20,
    "main_run_e20_wide": ModelConfig.main_run_e20_wide,
}


def _batch(manifest: str, seed: int, seq_len: int, batch_size: int):
    data = PretrainData(manifest, domain_weights=dict(INITIAL_DOMAIN_WEIGHTS))
    rng = np.random.default_rng(seed)
    b = data.sample_batch(batch_size, seq_len, rng)
    return torch.tensor(b[:, :-1], dtype=torch.long), torch.tensor(b[:, 1:], dtype=torch.long)


@torch.no_grad()
def _ce_and_gate(model, x, y, device):
    model.eval()
    model.reset_routing_stats()
    model.set_routing_stats(True)
    _logits, ce, _aux, _z = model(x.to(device), labels=y.to(device), return_logits=True)
    gate = [float(v) for v in model.routing_stats()["overall"]["gate_share"]]
    model.set_routing_stats(False)
    return float(ce), gate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "checkpoints" / "pretrain" / "latest.pt"))
    ap.add_argument("--config", choices=sorted(PRESETS), default="main_run_e20_wide")
    ap.add_argument("--manifest", default=str(ROOT / "data" / "shards" / "pretrain_v2" / "manifest.json"))
    ap.add_argument("--donors", default="auto", help="'auto' or comma list, e.g. 6,1,14,12")
    ap.add_argument("--expert-noise", type=float, default=0.002)
    ap.add_argument("--router-noise", type=float, default=0.005)
    ap.add_argument("--sweep", default="0.002,0.005,0.01,0.02,0.04",
                    help="comma list of router-noise values to evaluate ('' to skip)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-ce-delta", type=float, default=0.05)
    ap.add_argument("--min-clone-frac", type=float, default=0.5,
                    help="new expert share must be >= this fraction of its donor's diluted half-share")
    ap.add_argument("--manifest-eval-seed", type=int, default=20261219)
    ap.add_argument("--manifest-donor-seed", type=int, default=4242)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    target_cfg = PRESETS[args.config]()
    state = read_checkpoint(args.src, map_location="cpu")
    src_cfg = ModelConfig.from_dict(state["model_config"])
    print(f"[gate] source {args.src}: n_experts={src_cfg.n_experts} d_ff={src_cfg.d_ff} "
          f"step={state.get('step')} tokens={state.get('tokens_seen', 0) / 1e6:.1f}M", flush=True)
    print(f"[gate] target {args.config}: n_experts={target_cfg.n_experts} d_ff={target_cfg.d_ff}", flush=True)

    # 1) gate-share ranking on the continuation mixture (live weights)
    base, _ = model_from_state(state, device="cpu", use_ema=False)
    base = base.to(device)
    base.reset_routing_stats()
    base.set_routing_stats(True)
    with torch.no_grad():
        for i in range(8):
            x, y = _batch(args.manifest, args.manifest_donor_seed + i, 256, 8)
            base(x.to(device), labels=y.to(device), return_logits=False)
    shares = [float(v) for v in base.routing_stats()["overall"]["gate_share"]]
    base.set_routing_stats(False)
    ranked = sorted(range(len(shares)), key=lambda e: -shares[e])
    print("[gate] expert gate shares (v2 sample): "
          + " ".join(f"E{e}:{shares[e] * 100:.1f}%" for e in ranked), flush=True)
    if args.donors.strip().lower() == "auto":
        donors = ranked[: max(0, target_cfg.n_experts - src_cfg.n_experts)]
    else:
        donors = [int(x) for x in args.donors.split(",") if x.strip()]
    print(f"[gate] donors -> {donors}", flush=True)

    # expected diluted half-share for each new expert (clone of donors[j]) and the
    # minimum share a clone must keep to count as alive
    e0, e1 = src_cfg.n_experts, target_cfg.n_experts
    new_ids = list(range(e0, e1))
    half_expected = [shares[donors[(i - e0) % len(donors)]] * (e0 / e1) / 2.0 for i in new_ids]
    min_required = [args.min_clone_frac * h for h in half_expected]

    # 2) fixed-batch CE baseline
    x, y = _batch(args.manifest, args.manifest_eval_seed, 512, 4)
    base_ce, base_gate = _ce_and_gate(base, x, y, device)
    print(f"[gate] base CE={base_ce:.4f}  gate min={min(base_gate) * 100:.1f}% max={max(base_gate) * 100:.1f}%",
          flush=True)
    del base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3) sweep router noise
    sweep = [float(s) for s in args.sweep.split(",") if s.strip()] if args.sweep else []
    if args.router_noise not in sweep:
        sweep.append(args.router_noise)
    results = []
    t0 = time.time()
    for rn in sweep:
        m = expanded_model_from_state(
            state, target_cfg, donors=donors, expert_noise=args.expert_noise,
            router_noise=rn, seed=args.seed,
        ).to(device)
        ce, gate = _ce_and_gate(m, x, y, device)
        new_shares = gate[src_cfg.n_experts:]
        delta = ce - base_ce
        ok = (
            delta <= args.max_ce_delta
            and all(s >= m for s, m in zip(new_shares, min_required))
        )
        rec = {
            "router_noise": rn,
            "ce": round(ce, 4),
            "ce_delta": round(delta, 4),
            "donors": donors,
            "new_expert_shares": [round(s, 4) for s in new_shares],
            "new_expert_half_expected": [round(h, 4) for h in half_expected],
            "new_expert_min_required": [round(m, 4) for m in min_required],
            "old_expert_share_min": round(min(gate[: src_cfg.n_experts]), 4),
            "old_expert_share_max": round(max(gate[: src_cfg.n_experts]), 4),
            "pass": bool(ok),
        }
        results.append(rec)
        print(
            f"[gate] router_noise={rn:.3f}: CE={ce:.4f} delta={delta:+.4f} "
            f"new shares=[{', '.join(f'{s * 100:.1f}%' for s in new_shares)}] "
            f"(min required [{', '.join(f'{m * 100:.1f}%' for m in min_required)}]) "
            f"pass={ok}",
            flush=True,
        )
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chosen = next(r for r in results if abs(r["router_noise"] - args.router_noise) < 1e-12)
    summary = {
        "time_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds"),
        "src": str(args.src),
        "src_config": state["model_config"],
        "target_config": args.config,
        "donors": donors,
        "expert_noise": args.expert_noise,
        "router_noise_selected": args.router_noise,
        "min_clone_frac": args.min_clone_frac,
        "base_ce": round(base_ce, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "candidates": results,
        "selected": chosen,
        "gate_passed": bool(chosen["pass"]),
    }
    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[gate] SELECTED router_noise={args.router_noise}: "
          f"{'PASS' if chosen['pass'] else 'FAIL'} (donors={donors}, "
          f"ce_delta={chosen['ce_delta']:+.4f})", flush=True)
    return 0 if chosen["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
