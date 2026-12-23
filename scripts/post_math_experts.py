"""Post-training evaluation for the 6h math-expert run.

Runs quick fresh-math checkpoint eval, picks the best checkpoint, then runs
full fresh unseen eval + official 360 on it.  Logs to reports_s10/post_math_experts.log.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports_s10"
CKPT_DIR = Path(r"D:\loopmoe_math_experts_6h")


def run(cmd):
    print("[post] $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=False)


def main() -> int:
    py = sys.executable
    print(f"[post] start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    # ensure training is really finished
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_math_experts\\.py' } | Measure-Object).Count"],
        capture_output=True, text=True,
    )
    print(f"[post] train processes: {proc.stdout.strip()}", flush=True)
    quick_out = REPORTS / "math_experts_checkpoint_eval.json"
    run([py, "-X", "utf8", "-u", "scripts/eval_math_checkpoints.py",
         "--ckpt-dir", str(CKPT_DIR), "--out", str(quick_out)])
    if not quick_out.exists():
        print("[post] quick eval missing", flush=True)
        return 1
    rep = json.loads(quick_out.read_text(encoding="utf-8"))
    rows = rep["rows"]
    # best by total_ok, then math_word, then later step
    best = max(rows, key=lambda r: (r["total_ok"], r["math_word"], r["step"] or 0))
    print(f"[post] best checkpoint: {best['checkpoint']} "
          f"total={best['total_ok']}/{best['total_n']} word={best['math_word']}/{best['math_word_n']} "
          f"direct={best['math_direct']}/{best['math_direct_n']}", flush=True)
    best_path = best["checkpoint"]
    run([py, "-X", "utf8", "-u", "scripts/eval_fresh_unseen.py",
         "--core", best_path, "--out", str(REPORTS / "eval_fresh_unseen_math_experts.json")])
    run([py, "-X", "utf8", "-u", "scripts/eval_official_core.py",
         "--checkpoint", best_path, "--out", str(REPORTS / "eval_official_math_experts.json")])
    summary = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "best_checkpoint": best_path,
        "best_quick": {k: best[k] for k in ("step", "total_ok", "total_n", "math_word", "math_word_n",
                                             "math_direct", "math_direct_n")},
        "all_checkpoints": [
            {k: r[k] for k in ("checkpoint", "step", "total_ok", "total_n", "math_word", "math_word_n",
                               "math_direct", "math_direct_n")}
            for r in rows
        ],
        "baseline_fresh_test": {"math_word": "0/10", "math_direct": "1/5"},
    }
    for name in ("eval_fresh_unseen_math_experts.json", "eval_official_math_experts.json"):
        p = REPORTS / name
        if p.exists():
            try:
                summary[name] = json.loads(p.read_text(encoding="utf-8")).get("total") or json.loads(
                    p.read_text(encoding="utf-8")).get("ok")
            except Exception as exc:
                summary[name] = f"read error: {exc}"
    (REPORTS / "post_math_experts_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("[post] DONE", flush=True)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
