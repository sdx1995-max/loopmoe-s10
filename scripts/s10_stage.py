"""One s10 sequential-growth stage: grow one expert (+zero-pad) and specialize
it with targeted synthetic data + replay via SFT.

Example (stage 1 — E10: logic_truth bottom-up + logic_knights)::

    python scripts/s10_stage.py --init checkpoints/pretrain_s10/latest.pt \
        --expert 0 --delta 1024 \
        --categories logic_truth=4000,logic_knights=3000 \
        --tag st1_e10 --seed 9101

Steps
  1. load the source checkpoint (EMA weights) and grow expert ``--expert`` by
     ``--delta`` hidden units (function-preserving zero-pad; ``--delta 0`` skips
     growth for pure specialization stages);
  2. generate targeted synthetic examples for the requested categories
     (``logic_truth`` optionally with a bottom-up per-row CoT, ``--truth-bottom-up``)
     and mix them (``--target-repeat``) with a replay sample of ``data/sft/train.jsonl``;
  3. SFT-retrain the grown model and save the checkpoint + report under
     ``reports_s10/stage_<tag>.json``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.expand import grow_one_expert, save_warm_start_checkpoint  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.sft import (  # noqa: E402
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    load_examples_jsonl,
    save_examples_jsonl,
    tokenize_examples,
)
from loopmoe.synthetic import logic_gen, registry  # noqa: E402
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


def truth_bottom_up_example(rng: random.Random, difficulty: str) -> Dict[str, str]:
    """logic_truth with a bottom-up per-row evaluation trace (same prompt as the generator)."""
    lg = logic_gen
    nvars = 2 if difficulty == "easy" else (3 if difficulty == "medium" else 4)
    vars_ = lg._BOOL_VARS[:nvars]
    depth = 2 if nvars <= 3 else 3
    tree = lg._rand_tree(rng, vars_, depth)
    expr = lg._render_tree(tree)
    bits: List[str] = []
    lines = [f"F = {expr}", "Evaluate F bottom-up for every row:"]
    for value in range(1 << nvars):
        row = format(value, f"0{nvars}b")
        env = {v: int(b) for v, b in zip(vars_, row)}
        if nvars >= 4:
            # compact bottom-up for 4 variables (full sub-steps would exceed 1024 tokens):
            # evaluate the two top-level subexpressions, then combine.
            if isinstance(tree, str):
                out = env[tree]
                lines.append(f"{row}: F = {out}")
            elif tree[0] == "~":
                child = tree[1]
                cv = lg._eval_tree(child, env)
                out = 1 - cv
                lines.append(f"{row}: {lg._render_tree(child)} = {cv}; F = {out}")
            else:
                op, left, right = tree
                lv, rv = lg._eval_tree(left, env), lg._eval_tree(right, env)
                out = (lv & rv) if op == "&" else ((lv | rv) if op == "|" else (lv ^ rv))
                lines.append(
                    f"{row}: {lg._render_tree(left)} = {lv}; {lg._render_tree(right)} = {rv}; F = {out}"
                )
            bits.append(str(out))
            continue
        sub: List[str] = []
        out = lg._bool_lines(tree, env, sub)
        seen = set()
        uniq = []
        for s in sub:
            if s not in seen:
                seen.add(s)
                uniq.append(s)
        if uniq:
            lines.append(f"{row}: " + "; ".join(uniq) + f" -> F = {out}")
        else:
            lines.append(f"{row}: F = {out}")
        bits.append(str(out))
    answer = "".join(bits)
    order = ", ".join(format(v, f"0{nvars}b") for v in range(min(4, 1 << nvars)))
    instruction = (
        f"Make a truth table for F = {expr} with variables {', '.join(vars_)}. "
        f"Use rows in the order {order}, ... with 1 = true and 0 = false, "
        f"and give the output bits in that order."
    )
    response = "\n".join(lines + [f"Answer: {answer}"])
    return {"instruction": instruction, "response": response, "category": "logic_truth", "difficulty": difficulty}


def generate_targeted(categories: Dict[str, int], difficulties: List[str], seed: int,
                      truth_bottom_up: bool) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    rng = random.Random(seed + 77)
    for i, (raw_key, n) in enumerate(sorted(categories.items())):
        if ":" in raw_key:
            cat, dstr = raw_key.split(":", 1)
            cat_diffs = [d.strip() for d in dstr.split("+") if d.strip()]
        else:
            cat, cat_diffs = raw_key, difficulties
        if cat not in registry.CATEGORY_MODULE:
            raise SystemExit(f"unknown category {cat!r}")
        domain = cat.split("_", 1)[0]
        got = 0
        attempts = 0
        seen = set()
        while got < n and attempts < n * 4 + 50:
            attempts += 1
            batch_n = min(n - got + 16, max(32, n // 4))
            if cat == "logic_truth" and truth_bottom_up:
                for _ in range(batch_n):
                    ex = truth_bottom_up_example(rng, cat_diffs[got % len(cat_diffs)])
                    if ex["instruction"] in seen:
                        continue
                    seen.add(ex["instruction"])
                    examples.append({
                        "instruction": ex["instruction"], "prompt_kind": "plain", "context": "",
                        "response": ex["response"], "category": cat, "domain": domain,
                        "source": "s10_targeted",
                    })
                    got += 1
                    if got >= n:
                        break
            else:
                for ex in registry.iter_examples(
                    {cat: 1.0}, count=batch_n, seed=seed + 1000 * (i + 1) + attempts * 17,
                    difficulties=list(cat_diffs),
                ):
                    instr = ex["instruction"].strip()
                    if instr in seen:
                        continue
                    seen.add(instr)
                    examples.append({
                        "instruction": instr, "prompt_kind": "plain", "context": "",
                        "response": ex["response"].strip(), "category": cat, "domain": domain,
                        "source": "s10_targeted",
                    })
                    got += 1
                    if got >= n:
                        break
    return examples


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "pretrain_s10" / "latest.pt"))
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--delta", type=int, default=1024)
    ap.add_argument("--categories", required=True, help="e.g. logic_truth=4000,logic_knights=3000")
    ap.add_argument("--difficulties", default="easy,medium,hard")
    ap.add_argument("--truth-bottom-up", dest="truth_bottom_up", action="store_true", default=True)
    ap.add_argument("--no-truth-bottom-up", dest="truth_bottom_up", action="store_false")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--target-repeat", type=int, default=2)
    ap.add_argument("--replay-frac", type=float, default=0.25)
    ap.add_argument("--replay-base", default=str(ROOT / "data" / "sft" / "train.jsonl"))
    ap.add_argument("--data-out", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--reports-dir", default=str(ROOT / "reports_s10"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-tokens-per-batch", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-train-steps", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="enable model gradient checkpointing (needed for 20-expert models on 8GB)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.data_out is None:
        args.data_out = str(ROOT / "data" / "sft" / f"s10_{args.tag}.jsonl")
    if args.ckpt_dir is None:
        args.ckpt_dir = str(ROOT / "checkpoints" / f"s10_{args.tag}")
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    device = torch.device(args.device)

    # 1) load + optional growth
    model, state = load_model(args.init, device="cpu", use_ema=True)
    cfg = model.cfg
    old_widths = list(cfg.routed_widths())
    if args.delta > 0:
        warm_state = {"model_config": cfg.to_dict(), "model": model.state_dict()}
        new_cfg, new_sd = grow_one_expert(warm_state, args.expert, args.delta, seed=args.seed)
        model2 = LoopMoE(new_cfg)
        model2.load_state_dict(new_sd)
        save_warm_start_checkpoint(str(ckpt_dir / "init_grown.pt"), new_cfg, new_sd,
                                   meta={"operation": "grow_one_expert", "src": args.init,
                                         "expert": args.expert, "delta": args.delta})
        print(f"[stage] grew expert {args.expert}: {old_widths[args.expert]} -> "
              f"{new_cfg.routed_widths()[args.expert]} (widths={new_cfg.routed_widths()})", flush=True)
    else:
        new_cfg = cfg
        model2 = model
        print(f"[stage] no growth (delta=0); widths={new_cfg.routed_widths()}", flush=True)
    model2.gradient_checkpointing = bool(args.grad_checkpoint)
    total_params = sum(p.numel() for p in model2.parameters())
    print(f"[stage] model: {total_params / 1e6:.2f}M total params, "
          f"~{model2.num_active_parameters() / 1e6:.2f}M active/token", flush=True)

    # 2) targeted + replay data
    categories = parse_counts(args.categories)
    difficulties = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    targeted = generate_targeted(categories, difficulties, args.seed, args.truth_bottom_up)
    base_all = load_examples_jsonl(args.replay_base)
    rng = random.Random(args.seed + 4242)
    rng.shuffle(base_all)
    n_replay = int(round(len(base_all) * max(0.0, args.replay_frac)))
    replay = base_all[:n_replay]
    merged: List[Dict[str, Any]] = []
    for r in range(max(1, args.target_repeat)):
        for ex in targeted:
            e = dict(ex)
            e["stage_repeat"] = r
            merged.append(e)
    merged.extend(replay)
    rng.shuffle(merged)
    save_examples_jsonl(args.data_out, merged)
    print(f"[stage] data: targeted={len(targeted)} x{args.target_repeat} + replay={len(replay)} "
          f"= {len(merged)} -> {args.data_out}", flush=True)

    raw = load_examples_jsonl(args.data_out)
    items, tok_stats = tokenize_examples(tokenizer, raw, max_seq_len=1024)
    dataset = SFTDataset(items, pad_id=tokenizer.pad_id if tokenizer.pad_id is not None else 0)
    print(f"[stage] tokenized: kept {tok_stats.get('kept', len(items))}/{len(raw)} "
          f"({tok_stats}) tokens={dataset.summary()['tokens'] / 1e6:.2f}M", flush=True)

    # 3) SFT retrain
    scfg = SFTConfig(
        epochs=args.epochs, max_tokens_per_batch=args.max_tokens_per_batch,
        max_batch=args.max_batch, grad_accum=args.grad_accum, lr=args.lr,
        ema_decay=0.99, log_every_steps=20, ckpt_every_steps=args.ckpt_every,
        keep_checkpoints=args.keep_ckpts,
        seed=args.seed, use_autocast=(device.type == "cuda"),
        log_name=f"s10_{args.tag}_sft.jsonl",
    )
    trainer = SFTTrainer(model2, dataset, scfg, ckpt_dir=str(ckpt_dir),
                         reports_dir=str(reports_dir), device=str(device))
    print(f"[stage] SFT: steps/epoch={trainer.steps_per_epoch}, total={trainer.total_steps}, lr={args.lr}",
          flush=True)
    trainer.train(max_steps=args.max_train_steps)

    report = {
        "tag": args.tag,
        "init": args.init,
        "expert": args.expert,
        "delta": args.delta,
        "widths_before": old_widths,
        "widths_after": list(new_cfg.routed_widths()),
        "categories": categories,
        "difficulties": difficulties,
        "truth_bottom_up": args.truth_bottom_up,
        "targeted": len(targeted),
        "target_repeat": args.target_repeat,
        "replay": len(replay),
        "total_examples": len(merged),
        "tokens": dataset.summary()["tokens"],
        "tokenize_stats": tok_stats,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "sft_config": scfg.to_dict(),
        "steps_per_epoch": trainer.steps_per_epoch,
        "total_steps": trainer.total_steps,
        "step_reached": trainer.step,
        "ckpt_dir": str(ckpt_dir),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = reports_dir / f"stage_{args.tag}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage] wrote {out} ({report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
