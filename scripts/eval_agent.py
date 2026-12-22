"""Evaluate the external agent loop on held-out synthetic tasks (math by default).

Compares model-alone answers against the tool-using agent loop (planner +
FSM-guided decoding + numeric observation override), and test-time compute
variants (self-consistency majority vote, best-of-N verifier).

Example::

    python scripts/eval_agent.py --checkpoint checkpoints/star_r2/latest.pt --label star_r2
    python scripts/eval_agent.py --checkpoint checkpoints/sft/latest.pt --label sft \\
        --modes plain_greedy,agent_greedy,agent_sc --tasks-per-bucket 8

Writes ``reports/agent_eval_<label>.json``.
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

from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.eval import EVAL_SEED, build_eval_bank, exact_match, numeric_match  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

MODES: Dict[str, Dict[str, Any]] = {
    "plain_greedy": {"use_tools": False, "guided": False, "temperature": 0.0},
    "plain_sc": {"use_tools": False, "guided": False, "self_consistency": 3,
                 "consistency_temperature": 0.7},
    "agent_greedy": {"use_tools": True, "guided": True, "temperature": 0.0},
    "agent_sc": {"use_tools": True, "guided": True, "self_consistency": 3,
                 "consistency_temperature": 0.7},
    "agent_bestof": {"use_tools": True, "guided": True, "best_of_n": 3,
                     "best_of_temperature": 0.7},
}


def score(pred: str, gold: str) -> bool:
    return bool(numeric_match(pred, gold)) or bool(exact_match(pred, gold))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "star_r2" / "latest.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--label", default="agent")
    ap.add_argument("--modes", default="plain_greedy,agent_greedy,agent_sc")
    ap.add_argument("--domains", default="math")
    ap.add_argument("--tasks-per-bucket", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--use-raw", action="store_true")
    ap.add_argument("--n-loops", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"unknown mode {m!r}; known: {sorted(MODES)}")
    domains = [d.strip() for d in args.domains.split(",") if d.strip()] or ["math"]

    tokenizer = BPETokenizer.load(args.tokenizer)
    model, state = load_model(ckpt, device=args.device, use_ema=not args.use_raw, n_loops=args.n_loops)
    model.eval()
    bank = build_eval_bank(tokenizer, domains=domains, tasks_per_bucket=args.tasks_per_bucket,
                           seed=args.seed, max_prompt_tokens=180)
    tasks: List[Any] = []
    for dom, bmap in bank.items():
        for b, ts in bmap.items():
            tasks.extend(ts)
    print(
        f"[agent-eval] {args.label}: checkpoint {ckpt} kind={state.get('kind')} step={state.get('step')} "
        f"loops={model.cfg.n_loops} ema={not args.use_raw and bool(state.get('ema'))} · "
        f"{len(tasks)} {domains} tasks",
        flush=True,
    )

    results: Dict[str, Any] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}
    for mode in modes:
        cfg = AgentConfig(max_new_tokens=args.max_new, seed=args.seed, **MODES[mode])
        t_mode = time.time()
        per_bucket: Dict[str, Dict[str, int]] = {}
        correct = 0
        total = 0
        planned = 0
        tool_calls = 0
        rows: List[Dict[str, Any]] = []
        for i, task in enumerate(tasks):
            agent = Agent(model, tokenizer, cfg)
            tr = agent.run(task.prompt)
            ok = score(str(tr.get("answer", "")), str(task.answer))
            st = per_bucket.setdefault(task.bucket, {"correct": 0, "total": 0})
            st["total"] += 1
            st["correct"] += int(ok)
            correct += int(ok)
            total += 1
            planned += int(tr.get("planned") is not None)
            tool_calls += len(tr.get("tool_calls") or [])
            rows.append({
                "bucket": task.bucket, "category": task.category,
                "instruction": task.prompt, "gold": task.answer,
                "answer": tr.get("answer", ""), "final_text": str(tr.get("final_text", ""))[:300],
                "correct": bool(ok), "planned": tr.get("planned"),
                "tool_calls": tr.get("tool_calls", []),
                "override": bool(tr.get("observation_override")),
                "vote": tr.get("vote"), "best_of_n": tr.get("best_of_n"),
            })
            if (i + 1) % 8 == 0 or i + 1 == len(tasks):
                print(f"[agent-eval] {mode}: {i + 1}/{len(tasks)} "
                      f"acc={correct}/{total} ({correct / max(1, total) * 100:.1f}%)", flush=True)
        elapsed = round(time.time() - t_mode, 1)
        buckets = {b: {**v, "acc": v["correct"] / v["total"] if v["total"] else 0.0}
                   for b, v in per_bucket.items()}
        results[mode] = {
            "mode": mode,
            "config": {k: v for k, v in cfg.to_dict().items() if k in MODES[mode] or k in ("max_new_tokens",)},
            "correct": correct, "total": total, "acc": correct / total if total else 0.0,
            "by_bucket": buckets,
            "planned_rate": planned / total if total else 0.0,
            "tool_calls": tool_calls,
            "elapsed_s": elapsed,
            "tool_call_rate": (sum(1 for r in rows if r["tool_calls"]) / total) if total else 0.0,
        }
        samples[mode] = rows[:4]
        print(f"[agent-eval] {mode}: {correct}/{total} ({results[mode]['acc'] * 100:.1f}%) "
              f"in {elapsed:.1f}s · planned_rate={results[mode]['planned_rate'] * 100:.0f}% "
              f"tool_call_rate={results[mode]['tool_call_rate'] * 100:.0f}%", flush=True)

    report: Dict[str, Any] = {
        "label": args.label,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "kind": state.get("kind", "pretrain"),
        "step": state.get("step"),
        "n_loops": int(model.cfg.n_loops),
        "use_ema": bool((not args.use_raw) and state.get("ema")),
        "params_total": int(model.num_parameters()),
        "params_active": int(model.num_active_parameters()),
        "domains": domains,
        "tasks_per_bucket": args.tasks_per_bucket,
        "seed": args.seed,
        "max_new_tokens": args.max_new,
        "tasks": len(tasks),
        "modes": results,
        "samples": samples,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = Path(args.out) if args.out else ROOT / "reports" / f"agent_eval_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"[agent-eval] wrote {out} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
