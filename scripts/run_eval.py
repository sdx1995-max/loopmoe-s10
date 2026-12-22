"""Evaluate a LoopMoE checkpoint: held-out synthetic tasks, GSM8K, loop ablation, soup.

Examples::

    python scripts/run_eval.py --checkpoint checkpoints/pretrain/latest.pt --label pretrain
    python scripts/run_eval.py --checkpoint checkpoints/sft/latest.pt --label sft --gsm8k-limit 300
    python scripts/run_eval.py --checkpoint checkpoints/sft/latest.pt --label sft_sc \\
        --gsm8k-sc 5 --gsm8k-limit 150
    python scripts/run_eval.py --checkpoint checkpoints/sft/latest.pt --label sft \\
        --loop-ablation
    python scripts/run_eval.py --soup-ckpts checkpoints/sft/ckpt_a.pt,checkpoints/star_r1/latest.pt \\
        --label soup
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.eval import (  # noqa: E402
    EVAL_SEED,
    build_eval_bank,
    eval_gsm8k,
    eval_loop_ablation,
    eval_synthetic,
    evaluate_checkpoint,
    load_gsm8k_test,
    make_soup,
    summarize_synthetic,
)
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "sft" / "latest.pt"))
    ap.add_argument("--label", default="eval")
    ap.add_argument("--use-raw", action="store_true", help="use raw weights instead of EMA")
    ap.add_argument("--n-loops", type=int, default=None, help="override loop count for this evaluation")
    ap.add_argument("--tasks-per-bucket", type=int, default=24)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--domains", default="", help="comma list (default all five)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--loop-ablation", action="store_true")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--gsm8k-limit", type=int, default=0, help="evaluate GSM8K test (first N; 0 = skip)")
    ap.add_argument("--gsm8k-max-new", type=int, default=300)
    ap.add_argument("--gsm8k-batch", type=int, default=8)
    ap.add_argument("--gsm8k-file", default=str(ROOT / "downloads" / "gsm8k" / "test.parquet"))
    ap.add_argument("--gsm8k-sc", type=int, default=0, help="self-consistency samples per problem (0=off)")
    ap.add_argument("--gsm8k-temperature", type=float, default=0.7)
    ap.add_argument("--gsm8k-top-p", type=float, default=0.9)
    ap.add_argument("--gsm8k-seed", type=int, default=0)
    ap.add_argument("--gsm8k-save-records", action="store_true")
    ap.add_argument("--soup-ckpts", default="", help="comma list of checkpoints to average; overrides --checkpoint")
    ap.add_argument("--soup-weights", default="")
    ap.add_argument("--soup-raw", action="store_true", help="average raw weights instead of EMA")
    ap.add_argument("--soup-out", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    tokenizer = BPETokenizer.load(args.tokenizer)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()] or None
    report: Dict[str, Any] = {
        "label": args.label,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "args": vars(args).copy(),
    }

    ckpt = Path(args.checkpoint)
    if args.soup_ckpts:
        paths = [Path(p.strip()) for p in args.soup_ckpts.split(",") if p.strip()]
        weights = [float(w) for w in args.soup_weights.split(",")] if args.soup_weights else None
        soup_out = args.soup_out or str(ROOT / "checkpoints" / "soup" / "latest.pt")
        soup = make_soup(paths, weights=weights, use_ema=not args.soup_raw, out_path=soup_out)
        ckpt = Path(soup_out)
        report["soup"] = {
            "sources": [str(p) for p in paths],
            "weights": soup["soup"]["weights"],
            "use_ema": soup["soup"]["use_ema"],
            "out": str(soup_out),
        }
        print(f"[eval] soup -> {soup_out} from {len(paths)} checkpoints", flush=True)

    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")

    if not args.no_synthetic:
        res = evaluate_checkpoint(
            ckpt, tokenizer, device=args.device, use_ema=not args.use_raw,
            n_loops=args.n_loops, tasks_per_bucket=args.tasks_per_bucket,
            max_new_tokens=args.max_new, batch_size=args.batch_size,
            seed=args.seed, max_prompt_tokens=180,
        )
        res.pop("raw", None)
        report["synthetic"] = res
        ov = res["synthetic"]["overall"]
        print(
            f"[eval] {args.label} synthetic held-out: {ov['correct']}/{ov['total']} "
            f"({ov['acc'] * 100:.1f}%) loops={res['n_loops']} ema={res['use_ema']} "
            f"step={res['step']} in {res['elapsed_s']}s",
            flush=True,
        )
        for d, dd in res["synthetic"]["domains"].items():
            parts = " ".join(
                f"{b}:{dd[b]['acc'] * 100:.0f}%" for b in ("easy", "medium", "hard") if b in dd
            )
            print(f"[eval]   {d:9s} {dd['overall']['acc'] * 100:5.1f}%  {parts}", flush=True)

    if args.loop_ablation:
        model, state = load_model(ckpt, device=args.device, use_ema=not args.use_raw)
        bank = build_eval_bank(tokenizer, domains=domains, tasks_per_bucket=args.tasks_per_bucket,
                               seed=args.seed, max_prompt_tokens=180)
        abl = eval_loop_ablation(model, tokenizer, bank, max_new_tokens=args.max_new,
                                 batch_size=args.batch_size)
        report["loop_ablation"] = abl
        for k, v in abl["loops"].items():
            ov = v["overall"]
            print(f"[eval] loop ablation k={k}: {ov['correct']}/{ov['total']} ({ov['acc'] * 100:.1f}%)",
                  flush=True)
        del model

    if args.gsm8k_limit > 0:
        examples = load_gsm8k_test(args.gsm8k_file, limit=args.gsm8k_limit)
        if args.gsm8k_sc > 0:
            model, state = load_model(ckpt, device=args.device, use_ema=not args.use_raw,
                                      n_loops=args.n_loops)
            g = eval_gsm8k(
                model, tokenizer, examples, max_new_tokens=args.gsm8k_max_new,
                batch_size=args.gsm8k_batch, sampling=True,
                temperature=args.gsm8k_temperature, top_p=args.gsm8k_top_p,
                samples_per_problem=args.gsm8k_sc, seed=args.gsm8k_seed,
            )
            report["gsm8k_self_consistency"] = {
                k: v for k, v in g.items() if k != "records" or args.gsm8k_save_records
            }
            print(
                f"[eval] GSM8K self-consistency (n={g['examples']}, k={g['k']}): "
                f"first {g['first_correct']}/{g['examples']} ({g['first_acc'] * 100:.1f}%), "
                f"vote {g['vote_correct']}/{g['examples']} ({g['vote_acc'] * 100:.1f}%)",
                flush=True,
            )
        else:
            model, state = load_model(ckpt, device=args.device, use_ema=not args.use_raw,
                                      n_loops=args.n_loops)
            g = eval_gsm8k(
                model, tokenizer, examples, max_new_tokens=args.gsm8k_max_new,
                batch_size=args.gsm8k_batch, sampling=False,
            )
            report["gsm8k"] = {k: v for k, v in g.items() if k != "records" or args.gsm8k_save_records}
            print(
                f"[eval] GSM8K greedy (n={g['examples']}): {g['correct']}/{g['examples']} "
                f"({g['acc'] * 100:.1f}%)",
                flush=True,
            )

    report["total_elapsed_s"] = round(time.time() - t0, 1)
    out = Path(args.out) if args.out else ROOT / "reports" / f"eval_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out} in {report['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
