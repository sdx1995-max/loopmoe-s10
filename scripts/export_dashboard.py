"""Build the static LoopMoE dashboard (HTML) from training/eval/STaR reports.

Reads (all optional, whatever exists):
  reports/train_log.jsonl            pretraining log (event=="train")
  reports/mixture_history.jsonl      adaptive mixture updates
  reports/curriculum_history.jsonl   adaptive curriculum probes
  reports/eval_*.json                held-out evals, GSM8K, loop ablation, soup
  reports/star_r*.json               STaR rejection-sampling rounds
  reports/sft_log.jsonl, star_r*_sft.jsonl   SFT training logs

Also loads one checkpoint (soup > star_r2 > sft > pretrain) to measure expert
routing statistics on a small representative prompt bank and embeds them.

Usage::

    python scripts/export_dashboard.py --out reports/dashboard.html
    python scripts/export_dashboard.py --no-routing
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DOMAINS = ["english", "code", "math", "logic", "instruct"]
BUCKETS = ["easy", "medium", "hard"]

ROUTING_PROMPTS: List[tuple] = [
    ("plain", "Write a short story about a brave little mouse who finds a golden key."),
    ("plain", "Describe a quiet morning in a small village near the sea."),
    ("plain", "Explain why the sky is blue in simple words."),
    ("plain", "Write a short story about a robot who learns to paint."),
    ("plain", "Summarize the story: a fox tricks a crow into dropping its cheese."),
    ("tools", "Compute 12 + 7 * 3."),
    ("tools", "What is 148 * 37 - 19?"),
    ("tools", "Calculate the value of (45 + 55) * 6."),
    ("tools", "What is 900 / 15 + 27?"),
    ("tools", "How much is 84 - 19 * 2?"),
    ("plain", "If all cats are animals and some animals are black, are all cats black?"),
    ("plain", "Is the statement true or false? If it rains, the ground is wet. It rained."),
    ("plain", "What comes next in the sequence: 2, 4, 8, 16, ...?"),
    ("plain", "Which is greater, 7/9 or 5/7?"),
    ("tools", "What weekday is 2026-12-19?"),
    ("plain", "What is the output of this C program?\n```c\n#include <stdio.h>\nint main(){int a=3,b=4; printf(\"%d\\n\", a*b+1); return 0;}\n```"),
    ("plain", "Write a C function that returns the maximum of two integers."),
    ("plain", "What does this C++ code print?\n```cpp\n#include <iostream>\nint main(){int s=0; for(int i=1;i<=4;i++) s+=i; std::cout<<s;}\n```"),
    ("plain", "Fix the bug in this C code: int main(){int x = 5 return 0;}"),
    ("tools", "Convert 42 km to mi."),
    ("tools", "How many days are between 2024-02-28 and 2024-03-05?"),
    ("tools", "Count the words in this sentence: \"the quick brown fox jumps over the lazy dog\""),
    ("tools", "What is the speed of light?"),
    ("plain", "Is the sentiment of this sentence positive, negative, or neutral? \"The food was cold and awful.\""),
    ("plain", "Convert this sentence to uppercase: the meeting starts at noon."),
    ("plain", "Sort these words alphabetically: pear, apple, orange, banana."),
    ("plain", "What is the capital of France?"),
    ("plain", "Rewrite the sentence in the past tense: She walks to school every day."),
]


# ------------------------------------------------------------------ loading
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.exists():
        return out
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _downsample(items: Sequence[Any], max_points: int) -> List[Any]:
    n = len(items)
    if n <= max_points or max_points <= 1:
        return list(items)
    stride = (n - 1) / (max_points - 1)
    idx = sorted({int(round(i * stride)) for i in range(max_points)})
    return [items[i] for i in idx]


def collect_pretrain(reports: Path) -> Dict[str, Any]:
    log = read_jsonl(reports / "train_log.jsonl")
    train = [r for r in log if r.get("event") == "train" and "loss" in r]
    pts = _downsample(train, 420)
    curve = {
        "step": [int(r.get("step", 0)) for r in pts],
        "tokens": [float(r.get("tokens_seen", 0)) for r in pts],
        "loss": [float(r["loss"]) for r in pts],
        "loss_ema": [float(r.get("loss_ema", r["loss"])) for r in pts],
        "ce": [float(r.get("ce", 0.0)) for r in pts],
        "aux": [float(r.get("aux", 0.0)) for r in pts],
        "z": [float(r.get("z", 0.0)) for r in pts],
        "lr": [float(r.get("lr", 0.0)) for r in pts],
        "tok_s": [float(r.get("tok_per_s", 0.0)) for r in pts],
        "seq_len": [int(r.get("seq_len", 0)) for r in pts],
        "domains": {d: [] for d in DOMAINS},
    }
    dpts = [r for r in pts if isinstance(r.get("domain_loss"), dict)]
    curve["domain_tokens"] = [float(r.get("tokens_seen", 0)) for r in dpts]
    for d in DOMAINS:
        curve["domains"][d] = [float(r["domain_loss"].get(d, float("nan"))) for r in dpts]

    last = train[-1] if train else {}
    summary = {
        "points": len(train),
        "step": int(last.get("step", 0)),
        "tokens_seen": float(last.get("tokens_seen", 0)),
        "progress": float(last.get("progress", 0.0)),
        "elapsed_s": float(last.get("elapsed_s", 0.0)),
        "eta_s": float(last.get("eta_s", 0.0)),
        "loss": float(last.get("loss", 0.0)),
        "loss_ema": float(last.get("loss_ema", last.get("loss", 0.0))),
        "ce": float(last.get("ce", 0.0)),
        "aux": float(last.get("aux", 0.0)),
        "z": float(last.get("z", 0.0)),
        "lr": float(last.get("lr", 0.0)),
        "tok_per_s": float(last.get("tok_per_s", 0.0)),
        "seq_len": int(last.get("seq_len", 0)),
        "domain_loss": last.get("domain_loss", {}),
        "finished": bool(train and int(last.get("step", 0)) >= 61035),
    }
    # best (lowest) EMA loss seen after warmup 5% of points, useful when finished
    if train:
        start = int(len(train) * 0.05)
        best = min(train[start:], key=lambda r: float(r.get("loss_ema", r.get("loss", 1e9))))
        summary["best_loss"] = float(best.get("loss_ema", best.get("loss", 0.0)))
        summary["best_step"] = int(best.get("step", 0))

    # periodic in-training task probes parsed from the text log
    probes: Dict[str, List[List[float]]] = {}
    probe_log = reports / "pretrain_train.log"
    if probe_log.exists():
        rx = re.compile(
            r"^\[probe\]\s+step\s+(\d+)\s+tok\s+([\d.]+)M\s+([A-Za-z_]+):"
            r"([\d.]+)/([\d.]+)/([\d.]+)"
        )
        try:
            for line in probe_log.read_text(encoding="utf-8", errors="replace").splitlines():
                m = rx.match(line.strip())
                if not m:
                    continue
                step, tok, dom = int(m.group(1)), float(m.group(2)), m.group(3)
                vals = [float(m.group(4)), float(m.group(5)), float(m.group(6))]
                probes.setdefault(dom, []).append([tok * 1e6, sum(vals) / 3.0, step])
        except OSError:
            pass

    mixture = read_jsonl(reports / "mixture_history.jsonl")
    mix = {
        "step": [int(m.get("step", 0)) for m in mixture],
        "tokens": [float(m.get("tokens_seen", 0)) for m in mixture],
        "before": {d: [float(m.get("weights_before", {}).get(d, 0.0)) for m in mixture] for d in DOMAINS},
        "after": {d: [float(m.get("weights_after", {}).get(d, 0.0)) for m in mixture] for d in DOMAINS},
        "loss_ema": {d: [float(m.get("loss_ema", {}).get(d, 0.0)) for m in mixture] for d in DOMAINS},
        "latest": mixture[-1] if mixture else None,
        "count": len(mixture),
    }

    cur_raw = read_jsonl(reports / "curriculum_history.jsonl")
    cur: Dict[str, Any] = {"domains": {}, "probes": len(cur_raw)}
    for ev in cur_raw:
        if ev.get("event") != "curriculum_probe":
            continue
        tok = float(ev.get("tokens_seen", 0))
        for d, info in (ev.get("domains") or {}).items():
            entry = cur["domains"].setdefault(
                d,
                {"tokens": [], "weights": {b: [] for b in BUCKETS}, "acc": {b: [] for b in BUCKETS},
                 "latest_weights": {}, "latest_acc": {}, "latest_tokens": 0, "latest_step": 0},
            )
            entry["tokens"].append(tok)
            entry["latest_tokens"] = tok
            entry["latest_step"] = int(ev.get("step", 0))
            for b in BUCKETS:
                entry["weights"][b].append(float((info.get("weights_after") or {}).get(b, 0.0)))
                entry["acc"][b].append(float((info.get("accuracies") or {}).get(b, 0.0)))
                entry["latest_weights"][b] = float((info.get("weights_after") or {}).get(b, 0.0))
                entry["latest_acc"][b] = float((info.get("accuracies") or {}).get(b, 0.0))
    probe_out = {
        d: {
            "tokens": [p[0] for p in pts_],
            "acc": [p[1] for p in pts_],
            "step": [p[2] for p in pts_],
        }
        for d, pts_ in probes.items()
        if pts_
    }
    return {"summary": summary, "curve": curve, "mixture": mix, "curriculum": cur, "probes": probe_out}


def summarize_eval_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(rep, dict):
        return None
    args = rep.get("args") or {}
    label = str(rep.get("label") or path.stem.replace("eval_", ""))
    syn = rep.get("synthetic") or {}
    synth = syn.get("synthetic") or {}
    ov = synth.get("overall") or syn.get("overall") or {}
    flow = rep.get("loop_ablation")
    abl = None
    if isinstance(flow, dict) and isinstance(flow.get("loops"), dict):
        abl = {
            k: {
                "overall": float((v.get("overall") or {}).get("acc", 0.0)),
                "domains": {d: float((dd.get("overall") or {}).get("acc", 0.0))
                            for d, dd in (v.get("domains") or {}).items()},
            }
            for k, v in sorted(flow["loops"].items(), key=lambda kv: int(kv[0]))
        }
    gsm = rep.get("gsm8k")
    gsm_sc = rep.get("gsm8k_self_consistency")
    return {
        "file": path.name,
        "label": label,
        "time_utc": rep.get("time_utc", ""),
        "overall": float(ov.get("acc", 0.0)),
        "correct": int(ov.get("correct", 0)),
        "total": int(ov.get("total", 0)),
        "domains": {
            d: {
                "acc": float((dd.get("overall") or {}).get("acc", 0.0)),
                "buckets": {b: float((dd.get(b) or {}).get("acc", 0.0)) for b in BUCKETS if b in dd},
                "by_category": dd.get("by_category") or {},
            }
            for d, dd in (synth.get("domains") or {}).items()
        },
        "n_loops": syn.get("n_loops"),
        "use_ema": syn.get("use_ema"),
        "step": syn.get("step"),
        "tokens_seen": syn.get("tokens_seen"),
        "elapsed_s": rep.get("total_elapsed_s"),
        "loop_ablation": abl,
        "gsm8k": None if not isinstance(gsm, dict) else {
            "acc": float(gsm.get("acc", 0.0)), "correct": int(gsm.get("correct", 0)),
            "examples": int(gsm.get("examples", 0)),
        },
        "gsm8k_sc": None if not isinstance(gsm_sc, dict) else {
            "first_acc": float(gsm_sc.get("first_acc", 0.0)),
            "vote_acc": float(gsm_sc.get("vote_acc", 0.0)),
            "k": int(gsm_sc.get("k", 0)), "examples": int(gsm_sc.get("examples", 0)),
            "first_correct": int(gsm_sc.get("first_correct", 0)),
            "vote_correct": int(gsm_sc.get("vote_correct", 0)),
        },
        "is_soup": bool(rep.get("soup")),
        "n_loops_override": args.get("n_loops"),
    }


def collect_evals(reports: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in sorted(reports.glob("eval_*.json")):
        s = summarize_eval_file(p)
        if s is not None:
            out.append(s)
    out.sort(key=lambda e: (str(e.get("time_utc") or ""), str(e.get("label") or "")))
    return out


def collect_agent_evals(reports: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in sorted(reports.glob("agent_eval_*.json")):
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(rep, dict) or not isinstance(rep.get("modes"), dict):
            continue
        out.append({
            "file": p.name,
            "label": str(rep.get("label") or p.stem.replace("agent_eval_", "")),
            "time_utc": rep.get("time_utc", ""),
            "checkpoint": rep.get("checkpoint", ""),
            "kind": rep.get("kind", ""),
            "step": rep.get("step"),
            "domains": rep.get("domains", []),
            "tasks": int(rep.get("tasks", 0)),
            "tasks_per_bucket": rep.get("tasks_per_bucket"),
            "seed": rep.get("seed", ""),
            "modes": {
                str(m): {
                    "acc": float((v or {}).get("acc", 0.0)),
                    "correct": int((v or {}).get("correct", 0)),
                    "total": int((v or {}).get("total", 0)),
                    "by_bucket": {
                        b: float(bv.get("acc", 0.0)) if isinstance(bv, dict) else float(bv or 0.0)
                        for b, bv in ((v or {}).get("by_bucket") or {}).items()
                    },
                    "planned_rate": float((v or {}).get("planned_rate", 0.0)),
                    "tool_call_rate": float((v or {}).get("tool_call_rate", 0.0)),
                    "elapsed_s": float((v or {}).get("elapsed_s", 0.0)),
                }
                for m, v in rep["modes"].items() if isinstance(v, dict)
            },
        })
    return out


def collect_star(reports: Path) -> List[Dict[str, Any]]:
    rounds: List[Dict[str, Any]] = []
    for p in sorted(reports.glob("star_r*.json")):
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rs = rep.get("rejection_stats") or {}
        rounds.append({
            "round": rep.get("round"),
            "file": p.name,
            "prompts": int(rs.get("prompts", 0)),
            "accepted_prompts": int(rs.get("accepted_prompts", 0)),
            "solve_rate": float(rs.get("solve_rate", 0.0)),
            "accepted_traces": int(rep.get("accepted_traces", 0)),
            "accepted_hints": int(rep.get("accepted_hints", 0)),
            "by_domain": {
                d: {"prompts": int(v.get("prompts", 0)), "solved": int(v.get("solved_prompts", 0)),
                    "solve_rate": float(v.get("solve_rate", 0.0))}
                for d, v in (rs.get("by_domain") or {}).items()
            },
            "merge": rep.get("merge") or {},
            "train": rep.get("train") or {},
            "elapsed_s": rep.get("elapsed_s"),
            "seed": rep.get("seed"),
        })
    return rounds


def collect_sft_logs(reports: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for p in sorted(list(reports.glob("*sft*.jsonl"))):
        rows = [r for r in read_jsonl(p) if r.get("event") == "sft" and "loss" in r]
        if not rows:
            continue
        pts = _downsample(rows, 200)
        last = rows[-1]
        best = min(rows, key=lambda r: float(r.get("loss", 1e9)))
        runs.append({
            "file": p.name,
            "points": len(rows),
            "final_loss": float(last.get("loss", 0.0)),
            "final_ce": float(last.get("ce", 0.0)),
            "best_loss": float(best.get("loss", 0.0)),
            "best_step": int(best.get("step", 0)),
            "steps": int(last.get("step", 0)),
            "total_steps": int(last.get("total_steps", 0)),
            "step_pts": [int(r.get("step", 0)) for r in pts],
            "loss_pts": [float(r.get("loss", 0.0)) for r in pts],
            "last_at": last,
        })
    return runs


def collect_routing(checkpoint: Path, tokenizer_path: Path, device: str = "cpu") -> Optional[Dict[str, Any]]:
    if not checkpoint.exists() or not tokenizer_path.exists():
        return None
    try:
        import torch
        from loopmoe.checkpoint import load_model
        from loopmoe.sft import prompt_text
        from loopmoe.tokenizer import BPETokenizer
    except Exception as e:  # pragma: no cover
        print(f"[dashboard] routing skipped (import): {e}", flush=True)
        return None
    t0 = time.time()
    try:
        tok = BPETokenizer.load(tokenizer_path)
        model, state = load_model(checkpoint, device=device, use_ema=True)
        model.eval()
        model.reset_routing_stats()
        model.set_routing_stats(True)
        texts = [prompt_text(instr, kind) for kind, instr in ROUTING_PROMPTS]
        with torch.no_grad():
            for text in texts:
                ids = tok.encode(text)
                if not ids:
                    continue
                x = torch.tensor([ids], dtype=torch.long, device=device)
                model.forward(x)
        stats = model.routing_stats()
        model.set_routing_stats(False)
        stats["checkpoint"] = str(checkpoint)
        stats["use_ema"] = bool(state.get("ema"))
        stats["step"] = state.get("step")
        stats["kind"] = state.get("kind", "pretrain")
        stats["prompts"] = len(texts)
        stats["elapsed_s"] = round(time.time() - t0, 2)
        return stats
    except Exception as e:  # pragma: no cover
        print(f"[dashboard] routing skipped (error): {type(e).__name__}: {e}", flush=True)
        return None


def pick_routing_checkpoint(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates = [
        ROOT / "checkpoints" / "soup" / "latest.pt",
        ROOT / "checkpoints" / "star_r2" / "latest.pt",
        ROOT / "checkpoints" / "sft" / "latest.pt",
        ROOT / "checkpoints" / "pretrain" / "latest.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------- HTML/JS
TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoopMoE Dashboard</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --panel2:#1b222c; --line:#2b3644;
          --text:#e6edf3; --muted:#8b98a9; --accent:#58a6ff; --good:#3fb950;
          --warn:#d29922; --bad:#f85149; --purple:#bc8cff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  header { padding:22px 28px 16px; border-bottom:1px solid var(--line);
           background:linear-gradient(180deg,#141a22,#0d1117); }
  header h1 { margin:0 0 4px; font-size:24px; letter-spacing:.2px; }
  header h1 span { color:var(--accent); }
  .sub { color:var(--muted); font-size:13px; }
  .badges { margin-top:12px; display:flex; flex-wrap:wrap; gap:8px; }
  .badge { background:var(--panel2); border:1px solid var(--line); color:var(--muted);
           border-radius:999px; padding:3px 11px; font-size:12px; }
  .badge b { color:var(--text); font-weight:600; }
  main { max-width:1240px; margin:0 auto; padding:20px 20px 60px; }
  .grid { display:grid; gap:16px; grid-template-columns:repeat(12,1fr); }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px;
          padding:16px 18px; grid-column:span 12; min-width:0; }
  .card.half { grid-column:span 6; }
  @media (max-width: 920px) { .card.half { grid-column:span 12; } }
  .card h2 { margin:0 0 4px; font-size:12.5px; text-transform:uppercase; letter-spacing:.9px;
             color:var(--muted); font-weight:600; }
  .card .hint { color:var(--muted); font-size:12px; margin:0 0 10px; }
  .kpis { display:flex; flex-wrap:wrap; gap:12px; margin:6px 0 12px; }
  .kpi { background:var(--panel2); border:1px solid var(--line); border-radius:10px;
         padding:9px 14px; min-width:120px; }
  .kpi .v { font-size:20px; font-weight:700; font-variant-numeric:tabular-nums; }
  .kpi .l { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.6px; }
  .bar { height:10px; border-radius:6px; background:var(--panel2); border:1px solid var(--line);
         overflow:hidden; margin:6px 0 2px; }
  .bar > i { display:block; height:100%; background:linear-gradient(90deg,#2f81f7,#58a6ff); }
  .legend { display:flex; flex-wrap:wrap; gap:12px; margin:4px 0 8px; font-size:12px; color:var(--muted); }
  .legend span { display:inline-flex; align-items:center; gap:6px; cursor:default; }
  .legend i { width:10px; height:10px; border-radius:3px; display:inline-block; }
  .chart-host { width:100%; min-height:60px; }
  .chart-host svg { display:block; width:100%; height:auto; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; margin-top:8px;
          display:block; overflow-x:auto; max-width:100%; }
  th, td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:right;
           font-variant-numeric:tabular-nums; white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; font-size:11.5px; text-transform:uppercase; letter-spacing:.4px; }
  td.up { color:var(--good); } td.down { color:var(--bad); }
  .tabs { display:flex; flex-wrap:wrap; gap:6px; margin:6px 0 10px; }
  .tab { background:var(--panel2); border:1px solid var(--line); color:var(--muted);
         border-radius:999px; padding:3px 11px; font-size:12px; cursor:pointer; }
  .tab.on { color:var(--text); border-color:var(--accent); }
  .heat { border-collapse:separate; border-spacing:3px; width:auto; margin-top:6px; }
  .heat td, .heat th { border:0; padding:5px 8px; text-align:center; border-radius:6px;
                       font-size:12px; min-width:44px; }
  .heat th { color:var(--muted); }
  .heat td.cell { color:#e6edf3; font-weight:600; }
  .heat td.rowh { text-align:right; color:var(--muted); font-weight:600; background:transparent; }
  .note { color:var(--muted); font-size:12px; margin-top:8px; }
  .pill { display:inline-block; border-radius:999px; padding:1px 8px; font-size:11.5px;
          border:1px solid var(--line); background:var(--panel2); margin-right:5px; }
  .pill.ok { border-color:#2f6f3f; color:var(--good); }
  .pill.warn { border-color:#6b5520; color:var(--warn); }
  .empty { color:var(--muted); font-style:italic; padding:10px 0; }
  footer { color:var(--muted); font-size:12px; text-align:center; padding:18px; border-top:1px solid var(--line); }
</style>
</head>
<body>
<header>
  <h1>Loop<span>MoE</span> Dashboard</h1>
  <div class="sub">From-scratch looped Mixture-of-Experts LM &mdash; pretraining, adaptive mixture &amp; curriculum, held-out evals, STaR rounds, expert routing.</div>
  <div class="badges" id="badges"></div>
</header>
<main id="app"></main>
<footer id="footer"></footer>
<script id="payload" type="application/json">__DATA__</script>
<script>
window.addEventListener('error', (e) => {
  window.__lastError = (e.message || '') + ' @' + (e.lineno || '') + ':' + (e.colno || '');
  const f = document.getElementById('footer');
  if (f) f.textContent = 'render error: ' + window.__lastError;
});
const DATA = JSON.parse(document.getElementById('payload').textContent);
const DC = {english:'#58a6ff', code:'#3fb950', math:'#d29922', logic:'#bc8cff', instruct:'#ff7b72'};
const BUCKETS = ['easy','medium','hard'];
const BC = {easy:'#3fb950', medium:'#d29922', hard:'#f85149'};
const NS = 'http://www.w3.org/2000/svg';
const $ = (s, r=document) => r.querySelector(s);

function h(tag, attrs={}, ...kids) {
  const e = document.createElement(tag);
  for (const [k,v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'html') e.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const kd of kids.flat()) {
    if (kd === null || kd === undefined || kd === false) continue;
    e.appendChild(typeof kd === 'string' || typeof kd === 'number' ? document.createTextNode(String(kd)) : kd);
  }
  return e;
}
function sv(tag, attrs={}, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
  for (const kd of kids.flat()) if (kd !== null && kd !== undefined) e.appendChild(kd);
  return e;
}
const fin = v => typeof v === 'number' && Number.isFinite(v);
function pct(v, d=1) { return ((fin(v) ? v : 0) * 100).toFixed(d) + '%'; }
function fmtInt(v) { return Math.round(v).toLocaleString('en-US'); }
function fmtBig(v) {
  if (v >= 1e9) return (v/1e9).toFixed(2) + 'B';
  if (v >= 1e6) return (v/1e6).toFixed(1) + 'M';
  if (v >= 1e3) return (v/1e3).toFixed(1) + 'K';
  return String(v);
}
function fmtDur(s) {
  if (!isFinite(s) || s <= 0) return '–';
  const hh = Math.floor(s/3600), mm = Math.floor((s%3600)/60);
  return hh > 0 ? hh + 'h ' + String(mm).padStart(2,'0') + 'm' : mm + 'm ' + String(Math.floor(s%60)).padStart(2,'0') + 's';
}
function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  const m = n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10;
  return m * p;
}
function ticks(min, max, n=4) {
  if (!(max > min)) max = min + 1;
  const out = [];
  for (let i = 0; i <= n; i++) out.push(min + (max - min) * i / n);
  return out;
}
function fmtTick(v) {
  if (Math.abs(v) >= 1000) return fmtBig(v);
  if (Math.abs(v) >= 1) return v.toFixed(v % 1 === 0 ? 0 : 1);
  return v.toFixed(3);
}

const pendingCharts = [];
function whenAttached(host, fn) {
  if (host.isConnected) fn();
  else pendingCharts.push(fn);
}

// series: [{name, color, points:[[x,y],...]}]
function lineChart(host, spec) {
  if (!host.isConnected) { pendingCharts.push(() => lineChart(host, spec)); return; }
  host.innerHTML = '';
  const W = Math.max(300, Math.round(host.clientWidth || 960)), H = spec.height || 260, M = {l:52, r:16, t:12, b:30};
  const series = (spec.series || []).filter(s => s.points && s.points.some(p => fin(p[0]) && fin(p[1])));
  if (!series.length) { host.appendChild(h('div', {class:'empty'}, 'No data yet.')); return; }
  let xs = [], ys = [];
  for (const s of series) for (const [x,y] of s.points) if (fin(x) && fin(y)) { xs.push(x); ys.push(y); }
  let xmin = Math.min(...xs), xmax = Math.max(...xs);
  if (xmin === xmax) xmax = xmin + 1;
  let ymin = spec.yMin !== undefined ? spec.yMin : Math.min(...ys);
  let ymax = spec.yMax !== undefined ? spec.yMax : Math.max(...ys);
  if (spec.zeroBase) ymin = Math.min(0, ymin);
  if (ymin === ymax) ymax = ymin + 1;
  const pad = (ymax - ymin) * 0.06;
  if (spec.yMin === undefined) ymin -= pad;
  if (spec.yMax === undefined) ymax += pad;
  if (spec.zeroBase && spec.yMin === undefined) ymin = Math.min(0, ymin + pad);
  const X = x => M.l + (x - xmin) / (xmax - xmin) * (W - M.l - M.r);
  const Y = y => M.t + (1 - (y - ymin) / (ymax - ymin)) * (H - M.t - M.b);
  const svg = sv('svg', {viewBox:`0 0 ${W} ${H}`, role:'img'});
  const yt = ticks(ymin, ymax, 4);
  for (const v of yt) {
    svg.appendChild(sv('line', {x1:M.l, x2:W-M.r, y1:Y(v), y2:Y(v), stroke:'#222b36', 'stroke-width':1}));
    const t = sv('text', {x:M.l-8, y:Y(v)+4, 'text-anchor':'end', fill:'#8b98a9', 'font-size':11});
    t.textContent = spec.yFmt ? spec.yFmt(v) : fmtTick(v);
    svg.appendChild(t);
  }
  const xt = ticks(xmin, xmax, spec.xTicks || 5);
  for (const v of xt) {
    const t = sv('text', {x:X(v), y:H-8, 'text-anchor':'middle', fill:'#8b98a9', 'font-size':11});
    t.textContent = spec.xFmt ? spec.xFmt(v) : fmtTick(v);
    svg.appendChild(t);
  }
  for (const s of series) {
    const pts = s.points.filter(p => fin(p[0]) && fin(p[1]));
    const d = pts.map((p,i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' ');
    if (s.fill) {
      const area = d + ' L' + X(pts[pts.length-1][0]).toFixed(1) + ',' + Y(Math.max(ymin, Math.min(0, ymax))).toFixed(1) +
                   ' L' + X(pts[0][0]).toFixed(1) + ',' + Y(Math.max(ymin, Math.min(0, ymax))).toFixed(1) + ' Z';
      svg.appendChild(sv('path', {d: area, fill: s.color, opacity: 0.10}));
    }
    svg.appendChild(sv('path', {d, fill:'none', stroke:s.color, 'stroke-width': s.width || 1.8,
                                'stroke-linejoin':'round', 'stroke-linecap':'round'}));
    if (spec.showLast !== false && pts.length) {
      const lp = pts[pts.length-1];
      svg.appendChild(sv('circle', {cx:X(lp[0]), cy:Y(lp[1]), r:3, fill:s.color}));
    }
  }
  host.appendChild(svg);
  if (spec.legend !== false) {
    const leg = h('div', {class:'legend'});
    for (const s of series) {
      const pts = s.points.filter(p => fin(p[1]));
      const last = pts.length ? (spec.yFmt ? spec.yFmt(pts[pts.length-1][1]) : fmtTick(pts[pts.length-1][1])) : '';
      leg.appendChild(h('span', {}, h('i', {style:`background:${s.color}`}), s.name + (last ? ' · ' + last : '')));
    }
    host.appendChild(leg);
  }
}

// groups: [{name, color, values:[...]}], labels: [...]
function barChart(host, labels, groups, opts={}) {
  if (!host.isConnected) { pendingCharts.push(() => barChart(host, labels, groups, opts)); return; }
  host.innerHTML = '';
  if (!labels.length || !groups.length) { host.appendChild(h('div', {class:'empty'}, 'No data yet.')); return; }
  const W = Math.max(300, Math.round(host.clientWidth || 960)), H = opts.height || 240, M = {l:52, r:16, t:12, b:46};
  const all = groups.flatMap(g => g.values.map(v => fin(v) ? v : 0));
  let ymax = opts.yMax !== undefined ? opts.yMax : Math.max(0.05, Math.max(...all) * 1.15);
  const pad = (ymax - 0) * 0.06; if (!opts.yMax) ymax += pad;
  const Y = v => M.t + (1 - v / ymax) * (H - M.t - M.b);
  const svg = sv('svg', {viewBox:`0 0 ${W} ${H}`, role:'img'});
  for (const v of ticks(0, ymax, 4)) {
    svg.appendChild(sv('line', {x1:M.l, x2:W-M.r, y1:Y(v), y2:Y(v), stroke:'#222b36'}));
    const t = sv('text', {x:M.l-8, y:Y(v)+4, 'text-anchor':'end', fill:'#8b98a9', 'font-size':11});
    t.textContent = opts.yFmt ? opts.yFmt(v) : pct(v, 0);
    svg.appendChild(t);
  }
  const slot = (W - M.l - M.r) / labels.length;
  const bw = Math.min(46, (slot * 0.8) / groups.length);
  labels.forEach((lab, i) => {
    const cx = M.l + slot * (i + 0.5);
    const totalW = bw * groups.length + 4 * (groups.length - 1);
    groups.forEach((g, gi) => {
      const v = fin(g.values[i]) ? g.values[i] : 0;
      const x = cx - totalW/2 + gi * (bw + 4);
      const y = Y(v);
      svg.appendChild(sv('rect', {x, y, width:bw, height:Math.max(0, Y(0)-y), rx:3, fill:g.color, opacity:0.88}));
      if (opts.valueLabels !== false && labels.length * groups.length <= 40) {
        const t = sv('text', {x:x+bw/2, y:y-4, 'text-anchor':'middle', fill:'#c9d1d9', 'font-size':10.5});
        t.textContent = opts.valFmt ? opts.valFmt(v) : pct(v, 0);
        if (y > M.t + 10) svg.appendChild(t);
      }
    });
    const t = sv('text', {x:cx, y:H-26, 'text-anchor':'middle', fill:'#c9d1d9', 'font-size':11.5});
    t.textContent = lab;
    svg.appendChild(t);
  });
  host.appendChild(svg);
  const leg = h('div', {class:'legend'});
  for (const g of groups) leg.appendChild(h('span', {}, h('i', {style:`background:${g.color}`}), g.name));
  host.appendChild(leg);
}

function heatColor(v, max) {
  const t = Math.max(0, Math.min(1, max > 0 ? v / max : 0));
  const r = Math.round(28 + t * (88 - 28)), g = Math.round(38 + t * (166 - 38)), b = Math.round(52 + t * (255 - 52));
  return `rgb(${r},${g},${b})`;
}

// ------------------------------------------------------------------ sections
function sectionPretrain(d) {
  const s = d.pretrain.summary;
  const card = h('div', {class:'card'});
  card.appendChild(h('h2', {}, 'Pretraining (500M tokens, from scratch)'));
  card.appendChild(h('div', {class:'hint'}, 'Live view of reports/train_log.jsonl · seq curriculum 256 → 512 → 1024 · WSD schedule · EMA 0.999'));
  const kp = h('div', {class:'kpis'});
  const addK = (label, val) => kp.appendChild(h('div', {class:'kpi'}, h('div', {class:'v'}, val), h('div', {class:'l'}, label)));
  addK('tokens', fmtBig(s.tokens_seen) + ' / 500M');
  addK('step', fmtInt(s.step) + ' / 61,035');
  addK('loss', s.loss.toFixed(4));
  addK('loss EMA', (s.loss_ema ?? s.loss).toFixed(4));
  addK('ce', s.ce.toFixed(4));
  addK('lr', s.lr.toExponential(2));
  addK('seq', String(s.seq_len));
  addK('tok/s', fmtBig(s.tok_per_s));
  addK('elapsed', fmtDur(s.elapsed_s));
  addK(s.finished ? 'total time' : 'eta', s.finished ? fmtDur(s.elapsed_s) : fmtDur(s.eta_s));
  if (s.best_loss !== undefined) addK('best EMA loss', s.best_loss.toFixed(4) + ' @ ' + fmtInt(s.best_step));
  card.appendChild(kp);
  const pctv = Math.max(0, Math.min(1, s.progress || (s.tokens_seen / 5e8)));
  card.appendChild(h('div', {class:'bar'}, h('i', {style:`width:${(pctv*100).toFixed(2)}%`})));
  const st = h('span', {class:'pill ' + (s.finished ? 'ok' : 'warn')}, s.finished ? 'finished' : 'in progress');
  card.appendChild(h('div', {class:'note'}, `${(pctv*100).toFixed(2)}% complete · `, st));
  return card;
}

function sectionLosses(d) {
  const c = d.pretrain.curve;
  const card = h('div', {class:'card half'});
  card.appendChild(h('h2', {}, 'Training loss'));
  card.appendChild(h('div', {class:'hint'}, 'total loss and cross-entropy vs tokens'));
  const host = h('div', {class:'chart-host'});
  card.appendChild(host);
  lineChart(host, {
    height: 240, zeroBase: false,
    xFmt: v => fmtBig(v), yFmt: v => v.toFixed(2),
    series: [
      {name:'loss', color:'#58a6ff', points: c.tokens.map((t,i) => [t, c.loss[i]]), width:1.2},
      {name:'loss EMA', color:'#d29922', points: c.tokens.map((t,i) => [t, (c.loss_ema || c.loss)[i]]), width:2.0},
      {name:'ce', color:'#3fb950', points: c.tokens.map((t,i) => [t, c.ce[i]]), width:1.2},
    ],
  });
  return card;
}

function sectionDomains(d) {
  const c = d.pretrain.curve;
  const card = h('div', {class:'card half'});
  card.appendChild(h('h2', {}, 'Domain loss (running)'));
  card.appendChild(h('div', {class:'hint'}, 'per-domain training cross-entropy vs tokens'));
  const host = h('div', {class:'chart-host'});
  card.appendChild(host);
  const series = Object.keys(c.domains).map(dm => ({
    name: dm, color: DC[dm] || '#999',
    points: c.domain_tokens.map((t,i) => [t, c.domains[dm][i]]),
  }));
  lineChart(host, {height: 240, xFmt: v => fmtBig(v), yFmt: v => v.toFixed(2), series});
  return card;
}

function sectionMixture(d) {
  const m = d.pretrain.mixture;
  const card = h('div', {class:'card half'});
  card.appendChild(h('h2', {}, 'Adaptive mixture weights'));
  card.appendChild(h('div', {class:'hint'}, m.count + ' updates · multiplicative EMA on domain loss (floor 5%, ceiling 50%)'));
  if (!m.count) { card.appendChild(h('div', {class:'empty'}, 'No mixture updates logged yet.')); return card; }
  const host = h('div', {class:'chart-host'});
  card.appendChild(host);
  const series = Object.keys(m.after).map(dm => ({
    name: dm, color: DC[dm] || '#999',
    points: m.tokens.map((t,i) => [t, m.after[dm][i]]),
  }));
  lineChart(host, {height: 230, xFmt: v => fmtBig(v), yFmt: v => (v*100).toFixed(0) + '%', zeroBase: true, series});
  const tbl = h('table');
  tbl.appendChild(h('tr', {}, h('th', {}, 'domain'), h('th', {}, 'initial'), h('th', {}, 'current'), h('th', {}, 'loss EMA')));
  const init = {english:0.40, code:0.20, math:0.15, logic:0.15, instruct:0.10};
  const lw = m.latest || {};
  for (const dm of Object.keys(m.after)) {
    const cur = m.after[dm][m.after[dm].length - 1];
    tbl.appendChild(h('tr', {}, h('td', {}, dm), h('td', {}, pct(init[dm] ?? 0, 0)),
      h('td', {class: cur > (init[dm] ?? 0) ? 'up' : 'down'}, pct(cur, 1)),
      h('td', {}, (() => { const v = (lw.loss_ema || {})[dm]; return v === undefined ? '–' : v.toFixed(3); })())));
  }
  card.appendChild(tbl);
  return card;
}

function sectionCurriculum(d) {
  const cur = d.pretrain.curriculum;
  const card = h('div', {class:'card half'});
  card.appendChild(h('h2', {}, 'Adaptive curriculum'));
  card.appendChild(h('div', {class:'hint'}, cur.probes + ' probes · bucket sampling weights track the 50–80% accuracy frontier'));
  const doms = Object.keys(cur.domains);
  if (!doms.length) { card.appendChild(h('div', {class:'empty'}, 'No curriculum probes logged yet.')); return card; }
  let active = doms[0];
  const tabs = h('div', {class:'tabs'});
  const host = h('div', {class:'chart-host'});
  const tbl = h('table');
  function render() {
    const e = cur.domains[active];
    tabs.innerHTML = '';
    for (const dm of doms) tabs.appendChild(h('button', {class:'tab' + (dm === active ? ' on' : ''), onclick: () => { active = dm; render(); }}, dm));
    const series = BUCKETS.filter(b => e.weights[b]).map(b => ({
      name: b + ' weight', color: BC[b],
      points: e.tokens.map((t,i) => [t, e.weights[b][i]]),
    }));
    lineChart(host, {height: 210, xFmt: v => fmtBig(v), yFmt: v => (v*100).toFixed(0) + '%', zeroBase: true, series});
    tbl.innerHTML = '';
    tbl.appendChild(h('tr', {}, h('th', {}, 'bucket'), h('th', {}, 'weight'), h('th', {}, 'accuracy')));
    for (const b of BUCKETS) {
      tbl.appendChild(h('tr', {}, h('td', {}, b), h('td', {}, pct(e.latest_weights[b] ?? 0, 1)), h('td', {}, pct(e.latest_acc[b] ?? 0, 1))));
    }
  }
  card.appendChild(tabs);
  card.appendChild(host);
  card.appendChild(tbl);
  render();
  return card;
}

function sectionEvals(d) {
  const card = h('div', {class:'card'});
  card.appendChild(h('h2', {}, 'Held-out evaluation'));
  const pr = (d.pretrain && d.pretrain.probes) || {};
  const pdoms = Object.keys(pr).filter(k => pr[k] && (pr[k].tokens || []).length);
  if (pdoms.length) {
    card.appendChild(h('div', {class:'hint'}, 'In-training task probes (3-bucket average accuracy vs tokens; diagnostic — probe seed differs from the held-out eval seed)'));
    const phost = h('div', {class:'chart-host'});
    card.appendChild(phost);
    lineChart(phost, {
      height: 230, xFmt: v => fmtBig(v), yFmt: v => (v*100).toFixed(0) + '%', yMin: 0, yMax: 1, zeroBase: true,
      series: pdoms.map(dm => ({name: dm, color: DC[dm] || '#999',
        points: pr[dm].tokens.map((t,i) => [t, pr[dm].acc[i]])})),
    });
  }
  card.appendChild(h('div', {class:'hint'}, 'Fresh synthetic tasks (seed ≠ training probes), exact-match accuracy · GSM8K test · loop ablation'));
  if (!d.evals.length) { card.appendChild(h('div', {class:'empty'}, 'No eval reports found yet (reports/eval_*.json).')); return card; }
  const labels = d.evals.map(e => e.label);
  const host = h('div', {class:'chart-host'});
  card.appendChild(host);
  const groups = Object.keys(DC).map(dm => ({name: dm, color: DC[dm], values: d.evals.map(e => (e.domains[dm] || {}).acc ?? 0)}));
  groups.push({name: 'overall', color: '#e6edf3', values: d.evals.map(e => e.overall)});
  barChart(host, labels, groups);

  const tbl = h('table');
  tbl.appendChild(h('tr', {}, h('th', {}, 'checkpoint'), ...Object.keys(DC).map(dm => h('th', {}, dm)), h('th', {}, 'overall'),
    h('th', {}, 'GSM8K greedy'), h('th', {}, 'GSM8K self-consistency'), h('th', {}, 'loops'), h('th', {}, 'step'), h('th', {}, 'weights')));
  for (const e of d.evals) {
    const g = e.gsm8k ? `${pct(e.gsm8k.acc, 1)} (${e.gsm8k.correct}/${e.gsm8k.examples})` : '–';
    const sc = e.gsm8k_sc ? `${pct(e.gsm8k_sc.vote_acc, 1)} vs ${pct(e.gsm8k_sc.first_acc, 1)} first (k=${e.gsm8k_sc.k}, n=${e.gsm8k_sc.examples})` : '–';
    tbl.appendChild(h('tr', {}, h('td', {}, e.label), ...Object.keys(DC).map(dm => h('td', {}, pct((e.domains[dm] || {}).acc ?? 0, 1))),
      h('td', {}, h('b', {}, pct(e.overall, 1))), h('td', {}, g), h('td', {}, sc),
      h('td', {}, e.n_loops ?? '–'), h('td', {}, e.step ?? '–'), h('td', {}, e.use_ema ? 'EMA' : 'raw')));
  }
  card.appendChild(tbl);

  // loop ablation
  const abls = d.evals.filter(e => e.loop_ablation);
  if (abls.length) {
    const sub = h('div', {class:'card', style:'margin-top:16px;background:var(--panel2)'});
    sub.appendChild(h('h2', {}, 'Loop ablation (same weights, fewer loop iterations)'));
    sub.appendChild(h('div', {class:'hint'}, 'Evaluates the trained weights while running only the first k loop iterations'));
    const ah = h('div', {class:'chart-host'});
    sub.appendChild(ah);
    const e = abls[abls.length - 1];
    const ks = Object.keys(e.loop_ablation);
    barChart(ah, ks.map(k => 'k = ' + k), [
      {name:'overall', color:'#58a6ff', values: ks.map(k => e.loop_ablation[k].overall)},
      ...Object.keys(DC).map(dm => ({name: dm, color: DC[dm], values: ks.map(k => (e.loop_ablation[k].domains[dm] ?? 0))})),
    ], {height: 210, yMax: 1});
    const at = h('table');
    at.appendChild(h('tr', {}, h('th', {}, 'loops'), h('th', {}, 'overall'), ...Object.keys(DC).map(dm => h('th', {}, dm))));
    for (const k of ks) {
      const r = e.loop_ablation[k];
      at.appendChild(h('tr', {}, h('td', {}, 'k = ' + k), h('td', {}, pct(r.overall, 2)),
        ...Object.keys(DC).map(dm => h('td', {}, pct(r.domains[dm] ?? 0, 1)))));
    }
    sub.appendChild(at);
    sub.appendChild(h('div', {class:'note'}, 'source: ' + e.label + ' · ' + e.file));
    card.appendChild(sub);
  }
  return card;
}

function sectionAgent(d) {
  const card = h('div', {class:'card'});
  const reps = d.agent_evals || [];
  card.appendChild(h('h2', {}, 'Agent loop on held-out tasks (tools vs model alone)'));
  if (!reps.length) {
    card.appendChild(h('div', {class:'hint'}, 'Compares model-alone answers with the tool-using agent loop (planner, FSM-guided decoding, numeric observation override) and test-time compute variants.'));
    card.appendChild(h('div', {class:'empty'}, 'No agent eval reports yet (reports/agent_eval_*.json).'));
    return card;
  }
  const r0 = reps[reps.length - 1];
  card.appendChild(h('div', {class:'hint'}, `Held-out ${(r0.domains || []).join(', ')} tasks (seed ${r0.seed}, ${r0.tasks_per_bucket || '?'}/bucket) · greedy vs planner + guided decoding vs self-consistency / best-of-N`));
  const MODE_LABEL = {plain_greedy:'model alone · greedy', plain_sc:'model alone · self-consistency',
    agent_greedy:'agent · tools + guided', agent_sc:'agent · tools + guided + majority vote', agent_bestof:'agent · tools + guided + best-of-N'};
  const tbl = h('table');
  tbl.appendChild(h('tr', {}, h('th', {}, 'checkpoint'), h('th', {}, 'mode'), h('th', {}, 'tasks'),
    h('th', {}, 'easy'), h('th', {}, 'medium'), h('th', {}, 'hard'), h('th', {}, 'overall'),
    h('th', {}, 'tool used'), h('th', {}, 'verified by planner'), h('th', {}, 'time')));
  for (const rep of reps) {
    for (const [mode, v] of Object.entries(rep.modes)) {
      tbl.appendChild(h('tr', {}, h('td', {}, rep.label), h('td', {}, MODE_LABEL[mode] || mode),
        h('td', {}, v.total), h('td', {}, pct(v.by_bucket.easy ?? 0, 0)), h('td', {}, pct(v.by_bucket.medium ?? 0, 0)),
        h('td', {}, pct(v.by_bucket.hard ?? 0, 0)), h('td', {}, h('b', {}, pct(v.acc, 1))),
        h('td', {}, pct(v.tool_call_rate, 0)), h('td', {}, pct(v.planned_rate, 0)), h('td', {}, v.elapsed_s.toFixed(1) + 's')));
    }
  }
  card.appendChild(tbl);
  card.appendChild(h('div', {class:'note'}, 'tool used = fraction of tasks where the agent executed a tool; verified by planner = fraction where a tool call was planned/verified against tool execution.'));
  return card;
}

function sectionStar(d) {
  const card = h('div', {class:'card half'});
  card.appendChild(h('h2', {}, 'STaR rounds (rejection sampling → SFT)'));
  card.appendChild(h('div', {class:'hint'}, 'Self-generated reasoning traces kept only when the final answer matches gold'));
  if (!d.star.length) { card.appendChild(h('div', {class:'empty'}, 'No STaR rounds yet (reports/star_r*.json).')); return card; }
  const host = h('div', {class:'chart-host'});
  card.appendChild(host);
  const labels = d.star.map(r => 'round ' + r.round);
  const doms = [...new Set(d.star.flatMap(r => Object.keys(r.by_domain || {})))];
  barChart(host, labels, doms.map(dm => ({name: dm, color: DC[dm] || '#999', values: d.star.map(r => ((r.by_domain || {})[dm] || {}).solve_rate ?? 0)})),
           {height: 200, yMax: 1});
  const tbl = h('table');
  tbl.appendChild(h('tr', {}, h('th', {}, 'round'), h('th', {}, 'prompts'), h('th', {}, 'solved'), h('th', {}, 'solve rate'),
    h('th', {}, 'traces kept'), h('th', {}, 'gold hints'), h('th', {}, 'train ex'), h('th', {}, 'time')));
  for (const r of d.star) {
    tbl.appendChild(h('tr', {}, h('td', {}, 'r' + r.round), h('td', {}, fmtInt(r.prompts)), h('td', {}, fmtInt(r.accepted_prompts)),
      h('td', {}, pct(r.solve_rate, 1)), h('td', {}, fmtInt(r.accepted_traces)), h('td', {}, fmtInt(r.accepted_hints)),
      h('td', {}, fmtInt(r.merge.total ?? 0)), h('td', {}, fmtDur(r.elapsed_s || 0))));
  }
  card.appendChild(tbl);
  for (const r of d.star) {
    const entries = Object.entries(r.by_domain || {}).map(([dm, v]) => `${dm} ${pct(v.solve_rate, 0)} (${v.solved}/${v.prompts})`).join(' · ');
    card.appendChild(h('div', {class:'note'}, `round ${r.round}: ${entries}`));
  }
  return card;
}

function sectionSft(d) {
  const card = h('div', {class:'card half'});
  card.appendChild(h('h2', {}, 'SFT loss curves'));
  card.appendChild(h('div', {class:'hint'}, 'Assistant-only cross-entropy on instruct data / STaR traces'));
  if (!d.sft.length) { card.appendChild(h('div', {class:'empty'}, 'No SFT logs yet.')); return card; }
  const host = h('div', {class:'chart-host'});
  card.appendChild(host);
  const colors = ['#58a6ff', '#3fb950', '#d29922', '#bc8cff', '#ff7b72'];
  lineChart(host, {height: 220, xFmt: v => 'step ' + fmtInt(v), yFmt: v => v.toFixed(2), showLast: true,
    series: d.sft.map((r, i) => ({name: r.file.replace('.jsonl',''), color: colors[i % colors.length], points: r.step_pts.map((s,j) => [s, r.loss_pts[j]])}))});
  const tbl = h('table');
  tbl.appendChild(h('tr', {}, h('th', {}, 'run'), h('th', {}, 'steps'), h('th', {}, 'final loss'), h('th', {}, 'best loss'), h('th', {}, 'final ce')));
  for (const r of d.sft) {
    tbl.appendChild(h('tr', {}, h('td', {}, r.file), h('td', {}, `${r.steps}/${r.total_steps}`), h('td', {}, r.final_loss.toFixed(4)),
      h('td', {}, `${r.best_loss.toFixed(4)} @ ${r.best_step}`), h('td', {}, r.final_ce.toFixed(4))));
  }
  card.appendChild(tbl);
  return card;
}

function sectionRouting(d) {
  const r = d.routing;
  const card = h('div', {class:'card'});
  const heading = r
    ? `Expert routing (${r.n_experts} routed + ${r.n_shared ?? '?'} shared, top-${r.top_k ?? '?'})`
    : 'Expert routing';
  card.appendChild(h('h2', {}, heading));
  if (!r) { card.appendChild(h('div', {class:'empty'}, 'Routing statistics not available (no checkpoint loaded).')); return card; }
  card.appendChild(h('div', {class:'hint'},
    `checkpoint ${r.kind || ''} step ${r.step ?? '?'} · ${r.prompts} prompts · ${r.n_loops} loops × ${r.n_layers_per_loop} block(s) · measured on CPU in ${r.elapsed_s}s`));
  const blocks = Object.entries(r.blocks || {});
  for (const [bname, b] of blocks) {
    const sub = h('div', {style:'margin-top:12px'});
    sub.appendChild(h('div', {class:'note', style:'color:var(--text);font-weight:600;margin-bottom:2px'}, `Block ${bname.replace('block','')} — expert gate share per loop (row sums = 1)`));
    const loops = Object.keys(b.per_loop || {}).sort((a,b2) => parseInt(a) - parseInt(b2));
    let maxShare = 0;
    for (const l of loops) for (const v of (b.per_loop[l].gate_share || [])) maxShare = Math.max(maxShare, v);
    const tbl = h('table', {class:'heat'});
    const head = h('tr', {}, h('th', {}, 'loop'), ...Array.from({length:r.n_experts}, (_,e) => h('th', {}, 'E' + e)),
      h('th', {}, 'tokens'));
    tbl.appendChild(head);
    for (const l of loops) {
      const pl = b.per_loop[l];
      const row = h('tr', {}, h('td', {class:'rowh'}, 'loop ' + (parseInt(l)+1)));
      for (let e = 0; e < r.n_experts; e++) {
        const gs = (pl.gate_share || [])[e] ?? 0, cs = (pl.share || [])[e] ?? 0;
        row.appendChild(h('td', {class:'cell', style:`background:${heatColor(cs, maxShare)}`, title:`count share ${pct(cs,1)} · gate share ${pct(gs,1)}`}, pct(cs, 1)));
      }
      row.appendChild(h('td', {}, fmtInt(pl.tokens)));
      tbl.appendChild(row);
    }
    sub.appendChild(h('div', {style:'overflow-x:auto'}, tbl));
    card.appendChild(sub);
  }
  card.appendChild(h('div', {class:'note'}, 'Cell colour/value = share of routed expert selections (top-3 counts); hover for gate-mass share. Shared expert is always on and not routed.'));
  return card;
}

// -------------------------------------------------------------------- build
function render() {
  const app = $('#app'); app.innerHTML = '';
  const meta = DATA.meta || {};
  const grid = h('div', {class:'grid'});
  app.appendChild(grid);
  const add = (el, half) => { if (el) { el.classList.add('card'); if (half) el.classList.add('half'); grid.appendChild(el); } };

  // header badges
  const arch = DATA.architecture || {};
  const badges = $('#badges');
  const items = [
    ['params', arch.params_total ? (arch.params_total/1e6).toFixed(2) + 'M total / ' + (arch.params_active/1e6).toFixed(2) + 'M active' : 'n/a'],
    ['architecture', arch.n_loops ? `${arch.n_loops} loops × ${arch.n_layers_per_loop} blocks` : 'n/a'],
    ['MoE', arch.n_experts ? `${arch.n_experts} routed + ${arch.n_shared} shared · top-${arch.top_k}` : 'n/a'],
    ['vocab', arch.vocab_size ? fmtInt(arch.vocab_size) : 'n/a'],
    ['context', arch.max_seq_len ? fmtInt(arch.max_seq_len) + ' tokens' : 'n/a'],
    ['tokenizer', arch.chars_per_token ? arch.chars_per_token.toFixed(2) + ' chars/token' : 'n/a'],
  ];
  for (const [k,v] of items) badges.appendChild(h('span', {class:'badge'}, k + ': ', h('b', {}, String(v))));

  grid.appendChild(sectionPretrain(DATA));
  grid.appendChild(sectionLosses(DATA));
  grid.appendChild(sectionDomains(DATA));
  grid.appendChild(sectionMixture(DATA));
  grid.appendChild(sectionCurriculum(DATA));
  grid.appendChild(sectionEvals(DATA));
  grid.appendChild(sectionAgent(DATA));
  grid.appendChild(sectionStar(DATA));
  grid.appendChild(sectionSft(DATA));
  grid.appendChild(sectionRouting(DATA));
  for (const fn of pendingCharts.splice(0)) { try { fn(); } catch (e) { console.error(e); } }

  $('#footer').textContent = `generated ${meta.generated_utc || ''} · sources: ${meta.sources || ''}`;
  window.__lastW = window.innerWidth;
}
render();
let __rzT = null;
window.addEventListener('resize', () => {
  if (__rzT) clearTimeout(__rzT);
  __rzT = setTimeout(() => {
    if (Math.abs(window.innerWidth - (window.__lastW || 0)) > 2) render();
  }, 120);
});
</script>
</body>
</html>
"""


def _architecture_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        import torch
        from loopmoe.config import ModelConfig
        from loopmoe.model import LoopMoE

        cfg = ModelConfig()
        m = LoopMoE(cfg)
        info = {
            "params_total": int(m.num_parameters()),
            "params_active": int(m.num_active_parameters()),
            "vocab_size": int(cfg.vocab_size),
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "n_layers_per_loop": int(cfg.n_layers_per_loop),
            "n_loops": int(cfg.n_loops),
            "n_experts": int(cfg.n_experts),
            "top_k": int(cfg.top_k),
            "n_shared": int(cfg.n_shared),
            "d_ff": int(cfg.d_ff),
            "max_seq_len": int(cfg.max_seq_len),
        }
    except Exception as e:  # pragma: no cover
        print(f"[dashboard] architecture info unavailable: {e}", flush=True)
    return info


def build_payload(reports: Path, routing: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    pretrain = collect_pretrain(reports)
    evals = collect_evals(reports)
    agent_evals = collect_agent_evals(reports)
    star = collect_star(reports)
    sft = collect_sft_logs(reports)
    arch = _architecture_info()
    # chars per token from data stats if available
    for cand in (ROOT / "data" / "tokenizer_info.json", ROOT / "data" / "tokenizer_stats.json"):
        if cand.exists():
            try:
                st = json.loads(cand.read_text(encoding="utf-8"))
                cpt = st.get("sample_chars_per_token") or st.get("chars_per_token")
                if cpt:
                    arch["chars_per_token"] = float(cpt)
                break
            except (OSError, json.JSONDecodeError, ValueError):
                pass
    return {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sources": "train_log.jsonl · mixture_history.jsonl · curriculum_history.jsonl · eval_*.json · agent_eval_*.json · star_r*.json · *sft*.jsonl · routing_stats",
        },
        "architecture": arch,
        "pretrain": pretrain,
        "evals": evals,
        "agent_evals": agent_evals,
        "star": star,
        "sft": sft,
        "routing": routing,
    }


def _finite_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so the JSON is strict."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_json(v) for v in obj]
    return obj


def render_html(payload: Dict[str, Any]) -> str:
    data = json.dumps(_finite_json(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("</", "<\\/")  # keep the inline JSON script safe
    return TEMPLATE.replace("__DATA__", data)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "dashboard.html"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--routing-checkpoint", default=None)
    ap.add_argument("--no-routing", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    reports = Path(args.reports)
    t0 = time.time()
    routing = None
    if not args.no_routing:
        ck = pick_routing_checkpoint(args.routing_checkpoint)
        if ck is not None:
            routing = collect_routing(ck, Path(args.tokenizer), device=args.device)
            if routing is not None:
                print(
                    f"[dashboard] routing stats from {ck} ({routing['prompts']} prompts, "
                    f"{routing['n_loops']} loops) in {routing['elapsed_s']}s",
                    flush=True,
                )

    payload = build_payload(reports, routing)
    html = render_html(payload)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out)
    data_out = out.parent / "dashboard_data.json"
    tmpj = data_out.with_name(data_out.name + ".tmp")
    tmpj.write_text(json.dumps(_finite_json(payload), ensure_ascii=False), encoding="utf-8")
    tmpj.replace(data_out)
    eval_n = len(payload["evals"])
    agent_n = len(payload.get("agent_evals", []))
    star_n = len(payload["star"])
    print(
        f"[dashboard] wrote {out} ({len(html.encode('utf-8')) / 1024:.0f} KB) + {data_out.name} · "
        f"{payload['pretrain']['summary']['points']} train points · {eval_n} evals · {agent_n} agent evals · "
        f"{star_n} STaR rounds · {payload['pretrain']['mixture']['count']} mixture updates in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
