"""Measure training-step GPU memory (allocated/reserved peaks) and step time
for the e20 architecture under different VRAM configurations.

Each case builds a fresh model, runs a few real TrainConfig optimizer steps on
the v2 mixture (same 8192 tokens/step when micro*accum is constant), and
records ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved`` plus
process-visible memory.  CUDA OOMs are caught and reported per case.

Cases:
  C0 baseline           d_ff=1024 micro 4 accum 2
  C1 micro2             d_ff=1024 micro 2 accum 4
  C2 grad-ckpt          d_ff=1024 micro 4 accum 2 grad_checkpoint
  C3 micro2+grad-ckpt   d_ff=1024 micro 2 accum 4 grad_checkpoint
  C4a d_ff=1280 m2      micro 2 accum 4   (uniform width scaling curve)
  C4b d_ff=1536 m2      micro 2 accum 4
  C4c d_ff=1280 m4      micro 4 accum 2   (expected near/over the limit)
  C4d d_ff=1536 m4      micro 4 accum 2   (expected OOM)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.data import PretrainData  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.plan import INITIAL_DOMAIN_WEIGHTS  # noqa: E402
from loopmoe.trainer import TrainConfig, Trainer  # noqa: E402

MIB = float(1024 * 1024)

CASES: List[Dict[str, Any]] = [
    {"name": "C0 baseline dff1024 m4", "d_ff": 1024, "micro_batch": 4, "grad_accum": 2, "grad_ckpt": False, "probe": True},
    {"name": "C1 micro2 dff1024 m2", "d_ff": 1024, "micro_batch": 2, "grad_accum": 4, "grad_ckpt": False},
    {"name": "C2 grad_ckpt dff1024 m4", "d_ff": 1024, "micro_batch": 4, "grad_accum": 2, "grad_ckpt": True},
    {"name": "C3 micro2+grad_ckpt dff1024", "d_ff": 1024, "micro_batch": 2, "grad_accum": 4, "grad_ckpt": True},
    {"name": "C4a dff1280 m2", "d_ff": 1280, "micro_batch": 2, "grad_accum": 4, "grad_ckpt": False},
    {"name": "C4b dff1536 m2", "d_ff": 1536, "micro_batch": 2, "grad_accum": 4, "grad_ckpt": False},
    {"name": "C4c dff1280 m4", "d_ff": 1280, "micro_batch": 4, "grad_accum": 2, "grad_ckpt": False},
    {"name": "C4d dff1536 m4", "d_ff": 1536, "micro_batch": 4, "grad_accum": 2, "grad_ckpt": False},
]


def _cfg(d_ff: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=8192, d_model=512, n_heads=8, n_layers_per_loop=2, n_loops=3,
        d_ff=d_ff, n_experts=20, top_k=3, n_shared=1, max_seq_len=1024,
    )


def run_case(case: Dict[str, Any], manifest: str, tokenizer_path: str, steps: int = 3) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"name": case["name"], **{k: case[k] for k in ("d_ff", "micro_batch", "grad_accum", "grad_ckpt")}}
    t0 = time.time()
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        cfg = _cfg(int(case["d_ff"]))
        model = LoopMoE(cfg)
        model.gradient_checkpointing = bool(case["grad_ckpt"])
        data = PretrainData(manifest, domain_weights=dict(INITIAL_DOMAIN_WEIGHTS))
        tcfg = TrainConfig(
            total_tokens=500_000_000, seq_schedule=((0.0, 1024),),
            micro_batch=int(case["micro_batch"]), grad_accum=int(case["grad_accum"]),
            lr=3e-4, ema_decay=0.999, log_every_steps=10, ckpt_every_steps=0,
            mixture_update_tokens=0, probe_every_tokens=0, seed=1337, use_autocast=True,
        )
        tmp = Path(tempfile.mkdtemp(prefix="cal_vram_"))
        trainer = Trainer(model, data, tcfg, device="cuda", ckpt_dir=tmp / "ck", reports_dir=tmp / "rep")
        rec["params_total"] = sum(p.numel() for p in model.parameters())
        rec["params_active"] = model.num_active_parameters()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        for _ in range(steps):
            trainer.train_step()
        torch.cuda.synchronize()
        dt = time.time() - t1
        rec["steps"] = steps
        rec["step_ms"] = round(dt / steps * 1000.0, 1)
        rec["tok_per_s"] = round(8192 * steps / max(dt, 1e-9), 0)
        rec["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / MIB, 1)
        rec["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / MIB, 1)
        free, total = torch.cuda.mem_get_info()
        rec["mem_used_total_mib"] = round((total - free) / MIB, 1)

        if case.get("probe"):
            from loopmoe.adaptive import build_probe_bank, probe_domain
            from loopmoe.tokenizer import BPETokenizer

            tok = BPETokenizer.load(tokenizer_path)
            bank = build_probe_bank(tok, domains=["math"], tasks_per_bucket=24, seed=20261026)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t2 = time.time()
            with torch.no_grad():
                probe_domain(model, tok, bank["math"], max_prompt_tokens=180,
                             max_new_tokens=256, batch_size=24)
            torch.cuda.synchronize()
            rec["probe_s"] = round(time.time() - t2, 1)
            rec["probe_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / MIB, 1)
            rec["probe_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / MIB, 1)
        rec["ok"] = True
        del trainer
        del model
        torch.cuda.empty_cache()
    except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:  # noqa: B902
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    rec["elapsed_s"] = round(time.time() - t0, 1)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "shards" / "pretrain_v2" / "manifest.json"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--only", default="", help="comma list of case name prefixes to run (e.g. C0,C1)")
    ap.add_argument("--out", default=str(ROOT / "reports_e20" / "vram_calibration.json"))
    args = ap.parse_args(argv)
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    results = []
    for case in CASES:
        if only and not any(case["name"].startswith(p) for p in only):
            continue
        rec = run_case(case, args.manifest, args.tokenizer, steps=args.steps)
        results.append(rec)
        if rec.get("ok"):
            extra = ""
            if "probe_peak_alloc_mib" in rec:
                extra = (f" | probe_peak_alloc={rec['probe_peak_alloc_mib']} "
                         f"reserved={rec['probe_peak_reserved_mib']} ({rec['probe_s']}s)")
            print(
                f"[cal] {rec['name']:30s} params={rec['params_total']/1e6:6.2f}M "
                f"peak_alloc={rec['peak_alloc_mib']:7.1f} MiB peak_reserved={rec['peak_reserved_mib']:7.1f} MiB "
                f"total_used={rec['mem_used_total_mib']:7.1f} MiB step={rec['step_ms']:6.1f} ms "
                f"tok/s={rec['tok_per_s']:6.0f}{extra}",
                flush=True,
            )
        else:
            print(f"[cal] {rec['name']:30s} params={rec.get('params_total', 0)/1e6:6.2f}M OOM/ERR: {rec.get('error')}",
                  flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "cases": results}, indent=2), encoding="utf-8")
    print(f"[cal] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
