"""Selective math expert training on endlessly fresh procedural math data.

Loads the adopted 500m core checkpoint, freezes everything except selected
routed experts (+ routers), and streams unique fresh math examples generated
on the fly.  Time-based loop: runs until --hours elapsed (default 6h), saving
checkpoints periodically and logging to reports_s10/math_experts_train.jsonl.

Example:
  python scripts/train_math_experts.py --experts 4,10,0,7 --hours 6 \
      --ckpt-dir D:/loopmoe_math_experts_6h
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.fresh_math import FreshMathGenerator, load_forbidden_prompts, _norm  # noqa: E402
from loopmoe.sft import encode_example  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def lr_mult(progress: float, warmup: float = 0.02, stable: float = 0.28, min_frac: float = 0.1) -> float:
    p = max(0.0, min(1.0, float(progress)))
    if p < warmup:
        return max(0.05, p / max(1e-9, warmup))
    if p < warmup + stable:
        return 1.0
    t = (p - warmup - stable) / max(1e-9, 1.0 - warmup - stable)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * t))


def build_microbatch(
    gen: FreshMathGenerator,
    tok: BPETokenizer,
    max_tokens: int,
    max_batch: int,
    seq_len: int,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, int, int, int]:
    items: List[Tuple[List[int], List[int]]] = []
    total = 0
    for _ in range(max_batch * 4):
        ex = gen.next_example()
        p, r = encode_example(tok, ex)
        if len(r) < 2 or len(p) < 1:
            continue
        n = len(p) + len(r) - 1
        if n > seq_len:
            continue
        if items and total + n > max_tokens:
            break
        items.append((p, r))
        total += n
        if total >= max_tokens or len(items) >= max_batch:
            break
    if not items:
        raise RuntimeError("empty microbatch")
    B = len(items)
    L = max(len(p) + len(r) - 1 for p, r in items)
    x = torch.full((B, L), pad_id, dtype=torch.long)
    y = torch.full((B, L), -100, dtype=torch.long)
    for row, (p, r) in enumerate(items):
        full = p + r
        n = len(full) - 1
        x[row, :n] = torch.tensor(full[:-1], dtype=torch.long)
        lab = [-100] * len(p) + list(r)
        y[row, :n] = torch.tensor(lab[1:], dtype=torch.long)
    return x, y, total, sum(len(r) for _p, r in items), B


def collate_items(items: Sequence[Tuple[List[int], List[int]]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    B = len(items)
    L = max(len(p) + len(r) - 1 for p, r in items)
    x = torch.full((B, L), pad_id, dtype=torch.long)
    y = torch.full((B, L), -100, dtype=torch.long)
    sup = 0
    for row, (p, r) in enumerate(items):
        full = p + r
        n = len(full) - 1
        x[row, :n] = torch.tensor(full[:-1], dtype=torch.long)
        lab = [-100] * len(p) + list(r)
        y[row, :n] = torch.tensor(lab[1:], dtype=torch.long)
        sup += len(r)
    return x, y, sum(len(p) + len(r) - 1 for p, r in items), sup


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "s10_ntk_contpretrain_500m_sft2" / "latest.pt"))
    ap.add_argument("--experts", default="4,10,0,7", help="comma list of routed expert indices to train in both blocks")
    ap.add_argument("--no-router", action="store_true", help="freeze routers too (default: train routers)")
    ap.add_argument("--router-lr", type=float, default=2e-5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--aux-coef", type=float, default=0.003, help="training loss aux coef (does not modify model cfg)")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-tokens-per-batch", type=int, default=8192)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every-min", type=float, default=30.0)
    ap.add_argument("--dev-every-min", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--ckpt-dir", default=r"D:\loopmoe_math_experts_6h")
    ap.add_argument("--reports-dir", default=str(ROOT / "reports_s10"))
    ap.add_argument("--dev-file", default=str(ROOT / "data" / "eval" / "math_experts_dev.jsonl"))
    ap.add_argument("--dev-size", type=int, default=160)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "math_experts_train.jsonl"

    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    pad_id = int(tok.pad_id) if getattr(tok, "pad_id", None) is not None else 0
    forbidden = load_forbidden_prompts(ROOT)
    # dev set: fresh examples from a separate RNG stream, never used for training
    dev_path = Path(args.dev_file)
    dev_rows: List[dict] = []
    if dev_path.exists():
        dev_rows = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(dev_rows) < args.dev_size:
        dev_rows = []
        dev_gen = FreshMathGenerator(seed=args.seed + 777, forbidden_prompts=forbidden)
        dev_seen = set()
        while len(dev_rows) < args.dev_size:
            ex = dev_gen.next_example()
            k = _norm(ex["instruction"])
            if k in dev_seen:
                continue
            dev_seen.add(k)
            dev_rows.append(ex)
        dev_path.parent.mkdir(parents=True, exist_ok=True)
        dev_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")
    # dev prompts are also forbidden in training
    dev_forbidden = set(forbidden)
    dev_forbidden.update(_norm(r["instruction"]) for r in dev_rows)
    dev_items = []
    for r in dev_rows:
        p, resp = encode_example(tok, r)
        if len(p) + len(resp) - 1 <= args.seq_len:
            dev_items.append((p, resp))
    dev_batches = [dev_items[i : i + 16] for i in range(0, len(dev_items), 16)]

    t_init = time.time()
    model, state = load_model(args.init, device=str(device), use_ema=True, grad_checkpoint=True)
    model.eval()
    model.gradient_checkpointing = True
    for p in model.parameters():
        p.requires_grad_(False)
    expert_ids = [int(x) for x in args.experts.split(",") if x.strip() != ""]
    n_experts = int(model.cfg.n_experts)
    for e in expert_ids:
        if e < 0 or e >= n_experts:
            raise SystemExit(f"expert {e} out of range 0..{n_experts - 1}")
    trainable: List[torch.nn.Parameter] = []
    for blk in model.blocks:
        for e in expert_ids:
            for p in blk.moe.experts[e].parameters():
                p.requires_grad_(True)
                trainable.append(p)
    if not args.no_router:
        for blk in model.blocks:
            w = blk.moe.router.weight
            w.requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[math-sft] init={args.init} loaded in {time.time() - t_init:.1f}s", flush=True)
    print(f"[math-sft] experts={expert_ids} router_trainable={not args.no_router} "
          f"trainable={n_train:,}/{n_total:,} params (frozen={n_total - n_train:,})", flush=True)

    # optimizer param groups: experts vs router
    exp_params = [p for n, p in model.named_parameters() if p.requires_grad and ".router." not in n]
    router_params = [p for n, p in model.named_parameters() if p.requires_grad and ".router." in n]
    groups = []
    if exp_params:
        groups.append({"params": exp_params, "lr": args.lr, "weight_decay": args.weight_decay})
    if router_params:
        groups.append({"params": router_params, "lr": args.router_lr, "weight_decay": 0.0})
    base_lrs = [g["lr"] for g in groups]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    grad_params = [p for p in model.parameters() if p.requires_grad]

    step = 0
    tokens_seen = 0
    examples_seen = 0
    supervised_seen = 0
    elapsed_before = 0.0
    if args.resume:
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        if st.get("optimizer"):
            optimizer.load_state_dict(st["optimizer"])
        step = int(st.get("step", 0))
        tokens_seen = int(st.get("tokens_seen", 0))
        examples_seen = int(st.get("examples_seen", 0))
        elapsed_before = float((st.get("trackers") or {}).get("elapsed_seconds", 0.0))
        print(f"[math-sft] resumed from {args.resume} at step {step} elapsed {elapsed_before/60:.1f}m", flush=True)

    gen = FreshMathGenerator(seed=args.seed + step * 101, forbidden_prompts=dev_forbidden)
    budget_s = float(args.hours) * 3600.0
    t_train = time.time() - elapsed_before
    last_log = time.time()
    last_log_tokens = tokens_seen
    last_log_step = step
    last_ckpt_elapsed = elapsed_before
    last_dev_elapsed = elapsed_before
    last_dev_ce = None
    ckpt_every_s = float(args.ckpt_every_min) * 60.0
    dev_every_s = float(args.dev_every_min) * 60.0
    ckpt_paths: List[str] = []

    def elapsed_now() -> float:
        return time.time() - t_train

    def make_state(with_opt: bool) -> dict:
        st = {
            "version": 1,
            "kind": "sft",
            "step": step,
            "epoch": 0,
            "step_in_epoch": 0,
            "tokens_seen": tokens_seen,
            "examples_seen": examples_seen,
            "total_steps": 0,
            "model_config": model.cfg.to_dict(),
            "sft_config": {
                "experiment": "selective_math_experts_fresh_6h",
                "experts": expert_ids,
                "router": not args.no_router,
                "lr": args.lr,
                "router_lr": args.router_lr,
                "aux_coef": args.aux_coef,
                "hours": args.hours,
                "seed": args.seed,
                "fresh_math": "fresh_math_v1",
            },
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if with_opt else None,
            "ema": None,
            "rng": gen.rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "trackers": {"elapsed_seconds": elapsed_now(), "dev_ce": last_dev_ce},
        }
        return st

    def save_ckpt(tag: str, archive: bool) -> None:
        latest = ckpt_dir / "latest.pt"
        tmp = latest.with_name(latest.name + ".tmp")
        torch.save(make_state(with_opt=True), tmp)
        os.replace(tmp, latest)
        if archive:
            apath = ckpt_dir / f"ckpt_{step:07d}.pt"
            tmp2 = apath.with_name(apath.name + ".tmp")
            torch.save(make_state(with_opt=False), tmp2)
            os.replace(tmp2, apath)
            ckpt_paths.append(str(apath))
            print(f"[math-sft] archive {apath} (step {step}, elapsed {elapsed_now()/60:.1f}m)", flush=True)

    def eval_dev() -> float:
        model.eval()
        ce_num = 0.0
        ce_den = 0
        use_amp = device.type == "cuda"
        with torch.no_grad():
            for b in dev_batches:
                x, y, _act, sup = collate_items(b, pad_id)
                x = x.to(device)
                y = y.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext():
                    _l, ce, _a, _z = model(x, labels=y)
                ce_num += float(ce.detach()) * sup
                ce_den += sup
        model.train()
        return ce_num / max(1, ce_den)

    dev_ce0 = eval_dev()
    last_dev_ce = dev_ce0
    print(f"[math-sft] dev_ce@start={dev_ce0:.4f} (n={len(dev_items)} examples, {sum(len(r) for _, r in dev_items)} supervised tokens) "
          f"budget={args.hours}h seq={args.seq_len} tokens/micro={args.max_tokens_per_batch} max_batch={args.max_batch} "
          f"grad_accum={args.grad_accum}", flush=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "event": "start", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "init": args.init, "experts": expert_ids, "router_trainable": not args.no_router,
            "trainable": n_train, "total": n_total, "hours": args.hours, "seed": args.seed,
            "dev_ce0": dev_ce0, "seq_len": args.seq_len,
            "max_tokens_per_batch": args.max_tokens_per_batch, "max_batch": args.max_batch,
            "grad_accum": args.grad_accum, "lr": args.lr, "router_lr": args.router_lr,
            "aux_coef": args.aux_coef, "ckpt_dir": str(ckpt_dir),
        }) + "\n")

    model.train()
    last_loss = None
    last_ce = None
    last_aux = None
    last_gn = None
    while True:
        elapsed = elapsed_now()
        if args.max_steps and step >= args.max_steps:
            print(f"[math-sft] reached max_steps={args.max_steps}", flush=True)
            break
        if elapsed >= budget_s:
            print(f"[math-sft] time budget reached: {elapsed/3600:.3f}h >= {args.hours}h", flush=True)
            break
        progress = min(1.0, elapsed / budget_s)
        mult = lr_mult(progress, min_frac=args.min_lr_frac)
        for g, blr in zip(groups, base_lrs):
            g["lr"] = blr * mult
        optimizer.zero_grad(set_to_none=True)
        ce_sum = aux_sum = z_sum = 0.0
        tokens_step = examples_step = sup_step = 0
        for _ in range(args.grad_accum):
            x, y, act, sup, nb = build_microbatch(
                gen, tok, args.max_tokens_per_batch, args.max_batch, args.seq_len, pad_id
            )
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext():
                _logits, ce, aux, z = model(x, labels=y)
                loss = (ce + args.aux_coef * aux + model.cfg.router_z_loss_coef * z) / args.grad_accum
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss at step {step} (ce={float(ce)})")
            loss.backward()
            ce_sum += float(ce.detach()) / args.grad_accum
            aux_sum += float(aux.detach()) / args.grad_accum
            z_sum += float(z.detach()) / args.grad_accum
            tokens_step += act
            sup_step += sup
            examples_step += nb
            del x, y, _logits, ce, aux, z, loss
        grad_norm = float(torch.nn.utils.clip_grad_norm_(grad_params, 1.0))
        optimizer.step()
        step += 1
        tokens_seen += tokens_step
        examples_seen += examples_step
        supervised_seen += sup_step
        last_loss = ce_sum + args.aux_coef * aux_sum + model.cfg.router_z_loss_coef * z_sum
        last_ce = ce_sum
        last_aux = aux_sum
        last_gn = grad_norm

        now = time.time()
        if step % max(1, args.log_every) == 0 or step == 1:
            dt = max(1e-6, now - last_log)
            tok_s = (tokens_seen - last_log_tokens) / dt
            steps_dt = step - last_log_step
            elapsed = elapsed_now()
            vram = torch.cuda.memory_reserved() / (1024 * 1024) if device.type == "cuda" else 0.0
            rec = {
                "event": "step", "step": step, "elapsed_s": round(elapsed, 1),
                "progress": round(progress, 4), "tokens_seen": tokens_seen,
                "examples_seen": examples_seen, "supervised_seen": supervised_seen,
                "tokens_step": round(tokens_step / max(1, args.log_every), 1) if step > 1 else tokens_step,
                "examples_step": round(examples_step / max(1, args.log_every), 1) if step > 1 else examples_step,
                "lr": round(groups[0]["lr"], 8), "router_lr": round(groups[-1]["lr"], 8) if len(groups) > 1 else 0.0,
                "loss": round(last_loss, 5), "ce": round(last_ce, 5), "aux": round(last_aux, 5),
                "grad_norm": round(last_gn, 4), "tok_per_s": round(tok_s, 1),
                "vram_reserved_mb": round(vram, 1), "dev_ce": last_dev_ce,
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[math-sft] step {step} | {elapsed/60:6.1f}m/{args.hours*60:.0f}m | tok {tokens_seen/1e6:6.2f}M "
                  f"({tok_s/1e3:4.1f}k tok/s) | loss {last_loss:.4f} ce {last_ce:.4f} aux {last_aux:.3f} "
                  f"gn {last_gn:.2f} | lr {groups[0]['lr']:.2e} | dev {last_dev_ce:.4f} | vram {vram:.0f}MB", flush=True)
            last_log = now
            last_log_tokens = tokens_seen
            last_log_step = step

        elapsed = elapsed_now()
        if ckpt_every_s > 0 and elapsed - last_ckpt_elapsed >= ckpt_every_s:
            save_ckpt("periodic", archive=True)
            last_ckpt_elapsed = elapsed
        if dev_every_s > 0 and elapsed - last_dev_elapsed >= dev_every_s:
            last_dev_ce = eval_dev()
            last_dev_elapsed = elapsed_now()
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "dev", "step": step, "elapsed_s": round(elapsed_now(), 1),
                                     "dev_ce": round(last_dev_ce, 5)}) + "\n")
            print(f"[math-sft] dev_ce@{elapsed_now()/60:.0f}m step {step}: {last_dev_ce:.4f}", flush=True)

    elapsed = elapsed_now()
    # final full save + archive
    save_ckpt("final", archive=False)
    final_archive = ckpt_dir / f"ckpt_{step:07d}.pt"
    tmp = final_archive.with_name(final_archive.name + ".tmp")
    torch.save(make_state(with_opt=False), tmp)
    os.replace(tmp, final_archive)
    ckpt_paths.append(str(final_archive))
    last_dev_ce = eval_dev()
    summary = {
        "event": "done", "step": step, "elapsed_s": round(elapsed, 1),
        "hours": round(elapsed / 3600, 3), "tokens_seen": tokens_seen,
        "examples_seen": examples_seen, "supervised_seen": supervised_seen,
        "final_loss": last_loss, "final_ce": last_ce, "final_dev_ce": last_dev_ce,
        "ckpt_dir": str(ckpt_dir), "latest": str(ckpt_dir / "latest.pt"),
        "archives": ckpt_paths, "generator_categories": dict(gen.counts),
        "unique_prompts_generated": len(gen._seen_hashes),
        "tok_per_s_overall": round(tokens_seen / max(1.0, elapsed), 1),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    print(f"[math-sft] DONE step={step} elapsed={elapsed/3600:.3f}h tokens={tokens_seen/1e6:.2f}M "
          f"examples={examples_seen} final_loss={last_loss:.4f} final_dev_ce={last_dev_ce:.4f} "
          f"tok/s={summary['tok_per_s_overall']:.1f}", flush=True)
    print(f"[math-sft] latest={ckpt_dir / 'latest.pt'} archives={len(ckpt_paths)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
