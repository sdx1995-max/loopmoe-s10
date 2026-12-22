"""Supervised fine-tuning (SFT) of LoopMoE from a pretrained checkpoint.

Example::

    python scripts/train_sft.py --epochs 2 --lr 6e-4 \\
        --init checkpoints/pretrain/latest.pt \\
        --ckpt-dir checkpoints/sft --reports-dir reports
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.sft import (  # noqa: E402
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    load_examples_jsonl,
    tokenize_examples,
)
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--data", default=str(ROOT / "data" / "sft" / "train.jsonl"))
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "pretrain" / "latest.pt"))
    ap.add_argument("--use-raw", action="store_true", help="do not apply the pretraining EMA weights")
    ap.add_argument("--resume", default="none", help="SFT checkpoint path to resume from")
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "sft"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--tokens-per-batch", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N raw examples (debug)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--freeze-experts", action="store_true",
                    help="freeze routed+shared expert FFNs (train attention/router/embeddings only)")
    ap.add_argument("--lora-names", default="", help="comma list of LoRA adapter names to add/train")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-active", default="", help="adapter active during training (default: first of --lora-names)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def _tokenize_cache_path(data_path: Path, max_seq_len: int) -> Path:
    return data_path.with_suffix(f".tok{max_seq_len}.pt")


def main(argv=None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    t0 = time.time()
    tokenizer = BPETokenizer.load(args.tokenizer)
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"SFT data not found: {data_path} (run scripts/prepare_sft.py first)")
    raw = load_examples_jsonl(data_path)
    if args.limit > 0:
        raw = raw[: args.limit]

    cache_path = _tokenize_cache_path(data_path, args.max_seq_len)
    stat = data_path.stat()
    sig = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "max_seq_len": args.max_seq_len, "limit": args.limit}
    items = None
    tok_stats = None
    if not args.no_cache and cache_path.exists() and args.limit == 0:
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cached.get("sig") == sig:
                items = cached["items"]
                tok_stats = cached.get("stats", {})
                print(f"[sft] loaded tokenized cache {cache_path}", flush=True)
        except Exception as exc:  # pragma: no cover
            print(f"[sft] cache unreadable ({exc}); re-tokenizing", flush=True)
    if items is None:
        items, tok_stats = tokenize_examples(tokenizer, raw, max_seq_len=args.max_seq_len)
        if not args.no_cache and args.limit == 0:
            torch.save({"sig": sig, "items": items, "stats": tok_stats}, cache_path)
            print(f"[sft] wrote tokenized cache {cache_path}", flush=True)
    dataset = SFTDataset(items, pad_id=tokenizer.pad_id if tokenizer.pad_id is not None else 0)
    print(
        f"[sft] dataset: kept {tok_stats.get('kept', len(items))}/{len(raw)} examples "
        f"(dropped {tok_stats.get('dropped_too_long', 0)} too long) in {time.time() - t0:.1f}s; "
        f"{dataset.summary()['tokens'] / 1e6:.2f}M tokens, "
        f"{dataset.summary()['response_tokens'] / 1e6:.2f}M supervised; "
        f"domains={dataset.summary()['by_domain']}",
        flush=True,
    )

    resume_path = Path(args.resume) if args.resume and str(args.resume).lower() not in ("none", "false") else None
    lora_mode = bool(args.lora_names.strip())
    if lora_mode and resume_path is None:
        from loopmoe.checkpoint import apply_ema_shadow, read_checkpoint
        from loopmoe.config import ModelConfig
        from loopmoe.model import LoopMoE
        init_path = Path(args.init)
        if not init_path.exists():
            raise SystemExit(f"pretrained checkpoint not found: {init_path}")
        st = read_checkpoint(init_path, map_location="cpu")
        d = dict(st["model_config"])
        names = [x.strip() for x in args.lora_names.split(",") if x.strip()]
        existing = tuple(d.get("lora_names") or ())
        all_names = tuple(dict.fromkeys(list(existing) + names))
        d.update({
            "lora_rank": int(args.lora_rank or d.get("lora_rank") or 16),
            "lora_names": list(all_names),
            "lora_active": args.lora_active or names[0],
        })
        cfg_l = ModelConfig.from_dict(d)
        model = LoopMoE(cfg_l)
        missing, unexpected = model.load_state_dict(st["model"], strict=False)
        if unexpected or any((".lora_a." not in k and ".lora_b." not in k) for k in missing):
            raise SystemExit(f"lora load mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
        if not args.use_raw and st.get("ema"):
            apply_ema_shadow(model, st["ema"])
        model.to(device)
        model.eval()
        model.gradient_checkpointing = bool(args.grad_checkpoint)
        for p in model.parameters():
            p.requires_grad_(False)
        n_tr = 0
        _active = cfg_l.lora_active
        for n_, p in model.named_parameters():
            if (f".lora_a.{_active}_" in n_) or (f".lora_b.{_active}_" in n_):
                p.requires_grad_(True)
                n_tr += p.numel()
        state = st
        print(f"[sft] lora mode from {init_path}: names={all_names} active={cfg_l.lora_active} "
              f"trainable={n_tr:,}/{sum(p.numel() for p in model.parameters()):,}", flush=True)
    elif resume_path is not None:
        model, state = load_model(resume_path, device=str(device), use_ema=False,
                                  grad_checkpoint=args.grad_checkpoint)
        print(f"[sft] resuming SFT from {resume_path} (step {state.get('step', 0)})", flush=True)
    else:
        init_path = Path(args.init)
        if not init_path.exists():
            raise SystemExit(f"pretrained checkpoint not found: {init_path}")
        model, state = load_model(
            init_path, device=str(device), use_ema=not args.use_raw, grad_checkpoint=args.grad_checkpoint
        )
        ema_note = "EMA weights" if (not args.use_raw and state.get("ema")) else "raw weights"
        print(
            f"[sft] initialized from {init_path} ({state.get('kind', 'pretrain')} "
            f"step {state.get('step', '?')}, {ema_note})",
            flush=True,
        )

    if args.freeze_experts:
        frozen_n = trainable_n = 0
        for _n, _p in model.named_parameters():
            if ".experts." in _n or ".shared." in _n:
                _p.requires_grad_(False)
                frozen_n += _p.numel()
            else:
                trainable_n += _p.numel()
        print(f"[sft] freeze-experts: trainable={trainable_n:,} frozen={frozen_n:,}", flush=True)

    cfg = SFTConfig(
        epochs=args.epochs,
        max_tokens_per_batch=args.tokens_per_batch,
        max_batch=args.max_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        ema_decay=args.ema_decay,
        log_every_steps=args.log_every,
        ckpt_every_steps=args.ckpt_every,
        keep_checkpoints=args.keep_ckpts,
        seed=args.seed,
        use_autocast=(device.type == "cuda"),
    )
    trainer = SFTTrainer(
        model,
        dataset,
        cfg,
        ckpt_dir=args.ckpt_dir,
        reports_dir=args.reports_dir,
        device=str(device),
    )
    print(
        f"[sft] steps/epoch={trainer.steps_per_epoch} planned_total_steps={trainer.total_steps} "
        f"grad_accum={cfg.grad_accum} tokens/batch={cfg.max_tokens_per_batch} device={device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        flush=True,
    )
    if resume_path is not None:
        trainer.load_checkpoint(resume_path)
        print(f"[sft] resumed at step {trainer.step}, epoch {trainer.epoch}, step_in_epoch {trainer.step_in_epoch}",
              flush=True)
    trainer.train(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
