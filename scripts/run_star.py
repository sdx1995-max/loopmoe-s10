"""Run one STaR round: rejection-sample traces, mix with replay, retrain.

Example::

    python scripts/run_star.py --round 1 --init checkpoints/sft/latest.pt \\
        --counts math=300,logic=250,code=150,story=80,instruct=150 --gsm8k 150 \\
        --k 6 --epochs 1 --lr 3e-4 --ckpt-dir checkpoints/star_r1

Writes ``data/sft/star_r{N}.jsonl`` (accepted traces),
``data/sft/star_r{N}_train.jsonl`` (traces + replay), ``reports/star_r{N}.json``
(stats + config) and the retrained checkpoint under ``--ckpt-dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.sft import (  # noqa: E402
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    save_examples_jsonl,
    tokenize_examples,
)
from loopmoe.star import (  # noqa: E402
    RejectionConfig,
    build_star_category_prompts,
    build_star_prompts,
    merge_star_with_replay,
    rejection_sample,
)
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def parse_counts(text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = int(v)
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "sft" / "latest.pt"))
    ap.add_argument("--use-raw", action="store_true", help="start from raw weights instead of EMA")
    ap.add_argument("--counts", default="math=300,logic=250,code=150,story=80,instruct=150")
    ap.add_argument("--category-counts", default="",
                    help="comma list cat=count (e.g. logic_truth=250,logic_knights=250,code_output=250); "
                         "overrides --counts and skips the GSM8K bank")
    ap.add_argument("--gsm8k", type=int, default=150)
    ap.add_argument("--max-prompt-tokens", type=int, default=240)
    ap.add_argument("--k", type=int, default=6, help="samples per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--max-per-prompt", type=int, default=2)
    ap.add_argument("--hint-frac", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=None, help="default 5000 + round")
    ap.add_argument("--base-data", default=str(ROOT / "data" / "sft" / "train.jsonl"))
    ap.add_argument("--replay-frac", type=float, default=0.35)
    ap.add_argument("--star-repeat", type=int, default=2)
    ap.add_argument("--data-out", default=None)
    ap.add_argument("--merged-out", default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tokens-per-batch", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-train-steps", type=int, default=None)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.seed is None:
        args.seed = 5000 + 1000 * args.round
    if args.data_out is None:
        args.data_out = str(ROOT / "data" / "sft" / f"star_r{args.round}.jsonl")
    if args.merged_out is None:
        args.merged_out = str(ROOT / "data" / "sft" / f"star_r{args.round}_train.jsonl")
    if args.ckpt_dir is None:
        args.ckpt_dir = str(ROOT / "checkpoints" / f"star_r{args.round}")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    device = torch.device(args.device)
    tokenizer = BPETokenizer.load(args.tokenizer)
    init_path = Path(args.init)
    if not init_path.exists():
        raise SystemExit(f"initial checkpoint not found: {init_path}")
    model, state = load_model(init_path, device=str(device), use_ema=not args.use_raw)
    started_ema = bool((not args.use_raw) and state.get("ema"))
    print(
        f"[star] round {args.round}: init {init_path} (kind={state.get('kind')} step={state.get('step')} "
        f"ema={started_ema}) seed={args.seed}",
        flush=True,
    )

    counts = parse_counts(args.counts)
    category_counts = parse_counts(args.category_counts) if args.category_counts.strip() else None
    if category_counts:
        prompts = build_star_category_prompts(
            tokenizer, category_counts, max_prompt_tokens=args.max_prompt_tokens, seed=args.seed
        )
    else:
        prompts = build_star_prompts(
            tokenizer, counts, gsm8k_count=args.gsm8k,
            max_prompt_tokens=args.max_prompt_tokens, seed=args.seed,
        )
    print(
        f"[star] prompt bank: {len(prompts)} prompts "
        f"({dict(Counter(p['category'] for p in prompts))})",
        flush=True,
    )

    rcfg = RejectionConfig(
        samples=args.k, temperature=args.temperature, top_p=args.top_p,
        max_new_tokens=args.max_new, max_per_prompt=args.max_per_prompt,
        hint_frac=args.hint_frac, batch_size=args.batch_size, seed=args.seed,
    )
    accepted, rstats = rejection_sample(model, tokenizer, prompts, rcfg)
    n_star = sum(1 for e in accepted if e["source"] == "star")
    n_hint = sum(1 for e in accepted if e["source"] == "star_hint")
    save_examples_jsonl(args.data_out, accepted)
    print(
        f"[star] rejection sampling: solved {rstats['accepted_prompts']}/{rstats['prompts']} "
        f"({rstats['solve_rate'] * 100:.1f}%), accepted {n_star} traces + {n_hint} hints "
        f"in {rstats['elapsed_s']:.1f}s -> {args.data_out}",
        flush=True,
    )
    print(
        "[star] by domain: "
        + ", ".join(
            f"{d}:{v['solved_prompts']}/{v['prompts']}({v['solve_rate'] * 100:.0f}%)"
            for d, v in sorted(rstats["by_domain"].items())
        ),
        flush=True,
    )

    report: Dict[str, object] = {
        "round": args.round,
        "init": str(init_path),
        "init_meta": {
            "kind": state.get("kind"), "step": state.get("step"),
            "tokens_seen": state.get("tokens_seen"), "started_from_ema": started_ema,
        },
        "seed": args.seed,
        "counts": counts,
        "category_counts": category_counts,
        "max_prompt_tokens": args.max_prompt_tokens,
        "gsm8k": args.gsm8k,
        "rejection_config": rcfg.to_dict(),
        "rejection_stats": rstats,
        "accepted_traces": n_star,
        "accepted_hints": n_hint,
        "data_out": args.data_out,
    }

    if not args.skip_train:
        base = Path(args.base_data)
        if base.exists() and args.replay_frac > 0:
            merge = merge_star_with_replay(
                accepted, base, args.merged_out, replay_frac=args.replay_frac,
                star_repeat=args.star_repeat, seed=args.seed,
            )
            train_data = Path(args.merged_out)
        else:
            merge = {"out": args.data_out, "total": len(accepted), "star": len(accepted),
                     "replay": 0, "note": "no base data / replay disabled"}
            train_data = Path(args.data_out)
        report["merge"] = merge
        print(f"[star] training data: {merge}", flush=True)

        from loopmoe.sft import load_examples_jsonl

        raw = load_examples_jsonl(train_data)
        items, tok_stats = tokenize_examples(tokenizer, raw, max_seq_len=1024)
        dataset = SFTDataset(items, pad_id=tokenizer.pad_id if tokenizer.pad_id is not None else 0)

        # fresh model instance carrying the current weights (SFTTrainer builds optimizer/EMA)
        model2, _ = load_model(init_path, device=str(device), use_ema=not args.use_raw)
        cfg = SFTConfig(
            epochs=args.epochs,
            max_tokens_per_batch=args.tokens_per_batch,
            max_batch=args.max_batch,
            grad_accum=args.grad_accum,
            lr=args.lr,
            ema_decay=args.ema_decay,
            log_every_steps=20,
            ckpt_every_steps=500,
            keep_checkpoints=2,
            seed=args.seed,
            use_autocast=(device.type == "cuda"),
            log_name=f"star_r{args.round}_sft.jsonl",
        )
        trainer = SFTTrainer(
            model2, dataset, cfg, ckpt_dir=args.ckpt_dir,
            reports_dir=args.reports_dir, device=str(device),
        )
        print(
            f"[star] SFT: {len(dataset)} examples, {dataset.summary()['tokens'] / 1e6:.2f}M tokens, "
            f"steps/epoch={trainer.steps_per_epoch}, total={trainer.total_steps}, lr={args.lr}",
            flush=True,
        )
        trainer.train(max_steps=args.max_train_steps)
        report["train"] = {
            "config": cfg.to_dict(),
            "examples": len(dataset),
            "tokens": dataset.summary()["tokens"],
            "steps_per_epoch": trainer.steps_per_epoch,
            "total_steps": trainer.total_steps,
            "step_reached": trainer.step,
            "ckpt_dir": args.ckpt_dir,
            "sft_log": f"star_r{args.round}_sft.jsonl",
        }
    report["elapsed_s"] = round(time.time() - t0, 1)
    out = Path(args.reports_dir) / f"star_r{args.round}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[star] wrote {out} (total {report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
