"""Selective long-context fine-tuning (1024 -> 8192): YaRN RoPE + attention
temperature scaling, training ONLY attention (qkv/o_proj) + router gates while
all 20 experts (and embeddings/norms) stay 100% frozen.

Usage:
  python scripts/longctx_finetune.py --init checkpoints/s10_grpo1/step_0010.pt \
     --yarn-factor 8.0 --steps 400 --grad-accum 4 --lr 1e-4 \
     --out-dir checkpoints/s10_long8k
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from loopmoe.longctx import eval_long, load_for_long, load_val_docs, selective_parameter_groups  # noqa: E402


def lr_at(step: int, total: int, base: float, warmup: int, min_ratio: float) -> float:
    if warmup > 0 and step <= warmup:
        return base * step / warmup
    prog = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "s10_grpo1" / "step_0010.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "longctx" / "train.bin"))
    ap.add_argument("--val", default=str(ROOT / "data" / "longctx" / "val.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints" / "s10_long8k"))
    ap.add_argument("--tag", default="long8k")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-docs", type=int, default=4)
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--yarn-factor", type=float, default=8.0)
    ap.add_argument("--orig-len", type=int, default=1024)
    ap.add_argument("--mscale", type=float, default=0.0)
    ap.add_argument("--attn-temp-scale", type=float, default=1.0)
    ap.add_argument("--attn-temp-dynamic", type=float, default=0.0)
    ap.add_argument("--include-norms", action="store_true")
    ap.add_argument("--no-init-ema", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    torch.set_num_threads(max(1, args.num_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    overrides = {
        "max_seq_len": args.seq_len,
        "rope_yarn_factor": args.yarn_factor,
        "rope_yarn_orig_len": args.orig_len,
        "rope_yarn_mscale": args.mscale,
        "attn_temp_scale": args.attn_temp_scale,
        "attn_temp_dynamic": args.attn_temp_dynamic,
    }
    model, state = load_for_long(args.init, overrides, device=args.device, use_ema=not args.no_init_ema)
    cfg = model.cfg
    params, summary = selective_parameter_groups(model, include_norms=args.include_norms)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
    model.train()
    model.gradient_checkpointing = True

    buf = np.memmap(args.data, dtype=np.uint16, mode="r")
    n_tok = len(buf)
    rng = np.random.default_rng(args.seed)
    val_docs = load_val_docs(args.val, n=args.val_docs) if args.val_docs else []

    def sample():
        s = int(rng.integers(0, n_tok - args.seq_len - 1))
        chunk = np.asarray(buf[s:s + args.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(args.device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(args.device)
        return x, y

    def save_ckpt(step: int):
        rec = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": cfg.to_dict(),
            "ema": None,
            "step": step,
            "kind": f"longctx_{args.tag}",
            "trainable": {k: summary[k] for k in ("trainable_params", "total_params", "trainable_tensors")},
        }
        tmp = out_dir / f"step_{step:04d}.pt.tmp"
        torch.save(rec, tmp)
        dst = out_dir / f"step_{step:04d}.pt"
        tmp.replace(dst)
        torch.save(rec, out_dir / "latest.pt")
        return dst

    print(f"[longctx] init={args.init} trainable={summary['trainable_params']:,}/{summary['total_params']:,} "
          f"tensors={summary['trainable_tensors']} seq={args.seq_len} steps={args.steps} accum={args.grad_accum} lr={args.lr} "
          f"yarn={args.yarn_factor} mscale={args.mscale} temp={args.attn_temp_scale} dyn={args.attn_temp_dynamic}", flush=True)
    lf = log_path.open("a", encoding="utf-8")
    t0 = time.time()
    tok_seen = 0
    for step in range(1, args.steps + 1):
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        lr = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ce_sum = aux_sum = z_sum = 0.0
        for _micro in range(args.grad_accum):
            x, y = sample()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                _logits, ce, aux, z = model(x, labels=y)
                loss = (ce + cfg.aux_loss_coef * aux + cfg.router_z_loss_coef * z) / args.grad_accum
            loss.backward()
            ce_sum += float(ce.detach())
            aux_sum += float(aux.detach())
            z_sum += float(z.detach())
            tok_seen += args.seq_len
            del x, y, loss, ce, aux, z, _logits
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        if args.device.startswith("cuda") and (torch.cuda.memory_reserved() > (6500 << 20)):
            # WDDM spills to shared RAM when committed GPU memory nears 8 GB
            torch.cuda.empty_cache()
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {
                "step": step, "ce": round(ce_sum / args.grad_accum, 4), "aux": round(aux_sum / args.grad_accum, 4),
                "z": round(z_sum / args.grad_accum, 4), "lr": lr, "grad_norm": round(float(gn), 4),
                "tokens": tok_seen, "elapsed_s": round(time.time() - t0, 1),
                "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 0) if args.device.startswith("cuda") else 0,
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20, 0) if args.device.startswith("cuda") else 0,
            }
            if step % args.log_every == 0 or step == args.steps:
                print(f"[longctx] step {step}/{args.steps} ce={rec['ce']:.4f} aux={rec['aux']:.4f} gn={rec['grad_norm']:.3f} "
                      f"lr={lr:.2e} tok/s={tok_seen / max(1e-3, rec['elapsed_s']):.0f} elapsed={rec['elapsed_s']:.0f}s "
                      f"vram={rec['peak_reserved_mib']:.0f}MiB", flush=True)
            lf.write(json.dumps(rec) + "\n"); lf.flush()
        if args.ckpt_every and (step % args.ckpt_every == 0 or step == args.steps):
            if val_docs:
                model.eval()
                vr = eval_long(model, val_docs, max_seq=args.seq_len, device=args.device)
                model.train()
                print(f"[longctx] VAL step {step}: nll={vr['nll']:.4f} ppl={vr['ppl']:.2f} buckets=" +
                      " ".join(f"{k}:{v['nll']:.3f}" for k, v in vr["buckets"].items()), flush=True)
                lf.write(json.dumps({"step": step, "val": vr}) + "\n"); lf.flush()
            p = save_ckpt(step)
            print(f"[longctx] saved {p}", flush=True)
    lf.close()
    print(f"[longctx] done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
