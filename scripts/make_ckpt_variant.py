"""Create a checkpoint copy with modified model_config fields (weights unchanged).

Example:
  python scripts/make_ckpt_variant.py --init checkpoints/s10_grpo1/step_0010.pt \
     --out checkpoints/s10_ntk/init.pt --set max_seq_len=32768 \
     --set rope_dynamic_ntk=8.0 --set attn_temp_dynamic=0.1 --set rope_yarn_orig_len=1024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from loopmoe.checkpoint import read_checkpoint  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="key=value (int/float/bool parsed by existing type)")
    ap.add_argument("--kind", default="variant")
    args = ap.parse_args()
    state = read_checkpoint(args.init, map_location="cpu")
    cfg_d = dict(state["model_config"])
    for kv in args.set:
        k, v = kv.split("=", 1)
        cur = cfg_d.get(k)
        if isinstance(cur, bool):
            cfg_d[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            cfg_d[k] = int(v)
        elif isinstance(cur, float):
            cfg_d[k] = float(v)
        else:
            try:
                cfg_d[k] = int(v)
            except ValueError:
                try:
                    cfg_d[k] = float(v)
                except ValueError:
                    cfg_d[k] = v
    cfg = ModelConfig.from_dict(cfg_d)
    out = {
        "model": state["model"],
        "model_config": cfg.to_dict(),
        "ema": state.get("ema"),
        "step": state.get("step", 0),
        "kind": args.kind,
        "derived_from": args.init,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, p)
    print(f"wrote {p}: max_seq_len={cfg.max_seq_len} dyn_ntk={cfg.rope_dynamic_ntk} ntk_factor={cfg.rope_ntk_factor} temp_dyn={cfg.attn_temp_dynamic} yarn={cfg.rope_yarn_factor}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
