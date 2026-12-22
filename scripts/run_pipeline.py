"""Post-pretraining pipeline: wait for pretrain → eval → SFT → eval → STaR ×2 → eval → soup → dashboard.

Every stage is a separate child process (fresh GPU memory) whose output is appended
to ``reports/pipeline.log``; stage start/end lines are printed and also written to
``reports/pipeline_status.json``.

Examples::

    python scripts/run_pipeline.py --wait-pretrain          # full run, waits for pretraining
    python scripts/run_pipeline.py --list
    python scripts/run_pipeline.py --from-stage train_sft   # resume after a failure
    python scripts/run_pipeline.py --only dashboard
    python scripts/run_pipeline.py --skip wait_pretrain --from-stage eval_sft
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REPORTS = ROOT / "reports"
CKPTS = ROOT / "checkpoints"
PY = sys.executable

CKPT_EVAL_FLAGS = ["--tasks-per-bucket", "24", "--batch-size", "24", "--max-new", "512"]


def reports_dir_for(tag: str = "") -> Path:
    """Reports directory for a variant tag ('' = the original v1 run)."""
    return ROOT / (f"reports_{tag}" if tag else "reports")


def _stages(tag: str = "") -> List[Tuple[str, List[str]]]:
    """Stage commands for a variant tag; all checkpoint/data/report paths are
    suffixed with ``_<tag>`` so variants never overwrite each other ('' = v1)."""
    suffix = f"_{tag}" if tag else ""
    rep = reports_dir_for(tag)

    def ckpt(name: str) -> str:
        return str(CKPTS / f"{name}{suffix}" / "latest.pt")

    def ev_out(label: str) -> List[str]:
        return ["--out", str(rep / f"eval_{label}.json")]

    def ag_out(label: str) -> List[str]:
        return ["--out", str(rep / f"agent_eval_{label}.json")]

    sft_data = ROOT / "data" / "sft"
    return [
        ("wait_pretrain", []),
        ("eval_pretrain", [
            str(SCRIPTS / "run_eval.py"), "--checkpoint", ckpt("pretrain"),
            "--label", f"pretrain_base{suffix}", "--loop-ablation", *CKPT_EVAL_FLAGS,
            *ev_out(f"pretrain_base{suffix}"),
        ]),
        ("train_sft", [
            str(SCRIPTS / "train_sft.py"), "--init", ckpt("pretrain"),
            "--ckpt-dir", str(CKPTS / f"sft{suffix}"), "--reports-dir", str(rep),
            "--epochs", "2", "--lr", "6e-4",
        ]),
        ("eval_sft", [
            str(SCRIPTS / "run_eval.py"), "--checkpoint", ckpt("sft"),
            "--label", f"sft{suffix}", "--gsm8k-limit", "300", *CKPT_EVAL_FLAGS,
            *ev_out(f"sft{suffix}"),
        ]),
        ("eval_agent_sft", [
            str(SCRIPTS / "eval_agent.py"), "--checkpoint", ckpt("sft"),
            "--label", f"sft{suffix}", "--modes", "plain_greedy,agent_greedy,agent_sc",
            *ag_out(f"sft{suffix}"),
        ]),
        ("star_r1", [
            str(SCRIPTS / "run_star.py"), "--round", "1", "--init", ckpt("sft"),
            "--ckpt-dir", str(CKPTS / f"star_r1{suffix}"), "--reports-dir", str(rep),
            "--data-out", str(sft_data / f"star_r1{suffix}.jsonl"),
            "--merged-out", str(sft_data / f"star_r1{suffix}_train.jsonl"),
        ]),
        ("eval_star_r1", [
            str(SCRIPTS / "run_eval.py"), "--checkpoint", ckpt("star_r1"),
            "--label", f"star_r1{suffix}", "--gsm8k-limit", "300", *CKPT_EVAL_FLAGS,
            *ev_out(f"star_r1{suffix}"),
        ]),
        ("star_r2", [
            str(SCRIPTS / "run_star.py"), "--round", "2", "--init", ckpt("star_r1"),
            "--ckpt-dir", str(CKPTS / f"star_r2{suffix}"), "--reports-dir", str(rep),
            "--data-out", str(sft_data / f"star_r2{suffix}.jsonl"),
            "--merged-out", str(sft_data / f"star_r2{suffix}_train.jsonl"),
        ]),
        ("eval_star_r2", [
            str(SCRIPTS / "run_eval.py"), "--checkpoint", ckpt("star_r2"),
            "--label", f"star_r2{suffix}", "--gsm8k-limit", "300", "--loop-ablation",
            *CKPT_EVAL_FLAGS, *ev_out(f"star_r2{suffix}"),
        ]),
        ("eval_agent_star_r2", [
            str(SCRIPTS / "eval_agent.py"), "--checkpoint", ckpt("star_r2"),
            "--label", f"star_r2{suffix}", "--modes", "plain_greedy,agent_greedy,agent_sc,agent_bestof",
            *ag_out(f"star_r2{suffix}"),
        ]),
        ("eval_star_r2_sc", [
            str(SCRIPTS / "run_eval.py"), "--checkpoint", ckpt("star_r2"),
            "--label", f"star_r2_sc{suffix}", "--gsm8k-limit", "150", "--gsm8k-sc", "5",
            *CKPT_EVAL_FLAGS, *ev_out(f"star_r2_sc{suffix}"),
        ]),
        ("soup", [
            str(SCRIPTS / "run_eval.py"),
            "--soup-ckpts", ",".join(ckpt(n) for n in ("sft", "star_r1", "star_r2")),
            "--soup-out", str(CKPTS / f"soup{suffix}" / "latest.pt"),
            "--label", f"soup{suffix}", "--gsm8k-limit", "300", *CKPT_EVAL_FLAGS,
            *ev_out(f"soup{suffix}"),
        ]),
        ("dashboard", [
            str(SCRIPTS / "export_dashboard.py"), "--reports", str(rep),
            "--out", str(rep / "dashboard.html"),
            "--routing-checkpoint", ckpt("soup"),
        ]),
    ]


# --------------------------------------------------------------------- logging
class Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[pipeline {datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def _write_status(stage: str, state: str, extra: Optional[Dict[str, Any]] = None) -> None:
    rec = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stage": stage, "state": state}
    if extra:
        rec.update(extra)
    try:
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / "pipeline_status.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
        with (REPORTS / "pipeline_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- pretrain wait
_STEP_RE = re.compile(r"step\s+(\d+)/(\d+)")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=30,
            ).stdout
            return str(pid) in out
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_pretrain(
    log: Logger,
    poll_s: float = 30.0,
    reports_dir: Optional[Path] = None,
    pretrain_dir: Optional[Path] = None,
) -> bool:
    """Block until the background pretraining run reaches its final step."""
    reports = Path(reports_dir) if reports_dir is not None else REPORTS
    pretrain_ckpt = Path(pretrain_dir) if pretrain_dir is not None else (CKPTS / "pretrain")
    train_log = reports / "train_log.jsonl"
    text_log = reports / "pretrain_train.log"
    pid_file = reports / "pretrain.pid"
    pid = -1
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid = -1
    log(f"waiting for pretraining (pid {pid}); polling every {poll_s:.0f}s")
    t0 = time.time()
    last_report = 0.0
    while True:
        step, total, done_line = 0, 0, False
        if text_log.exists():
            try:
                tail = text_log.read_text(encoding="utf-8", errors="replace")[-4000:]
                matches = _STEP_RE.findall(tail)
                if matches:
                    step, total = int(matches[-1][0]), int(matches[-1][1])
                done_line = "[pretrain] done" in tail
            except OSError:
                pass
        if done_line or (total > 0 and step >= total and step > 0):
            # give the process a moment to flush the final checkpoint
            deadline = time.time() + 120
            while _pid_alive(pid) and time.time() < deadline:
                time.sleep(2)
            if not (pretrain_ckpt / "latest.pt").exists():
                log(f"pretraining reports done but {pretrain_ckpt / 'latest.pt'} is missing")
                return False
            log(f"pretraining finished: step {step}/{total} (waited {(time.time() - t0) / 60:.1f}m)")
            return True
        if pid > 0:
            alive = _pid_alive(pid)
        else:
            # no pid file: assume alive while the training log is still being updated
            try:
                age = time.time() - text_log.stat().st_mtime
            except OSError:
                age = 0.0
            alive = age < 900.0
        if not alive:
            # one more look in case the log line arrived right at exit
            time.sleep(2)
            try:
                tail = text_log.read_text(encoding="utf-8", errors="replace")[-4000:]
                if "[pretrain] done" in tail:
                    continue
            except OSError:
                pass
            log(f"ERROR: pretrain process {pid} is not running and training is at step {step}/{total}; aborting")
            return False
        now = time.time()
        if now - last_report >= 600:
            log(f"pretrain at step {step}/{total} ({100.0 * step / max(1, total):.1f}%)")
            last_report = now
        time.sleep(poll_s)


# -------------------------------------------------------------------- stages
def run_stage(name: str, cmd: List[str], log: Logger, log_path: Path) -> Tuple[bool, float]:
    t0 = time.time()
    full = [PY, "-X", "utf8", *cmd]
    log(f"START {name}: {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))}")
    _write_status(name, "running")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    try:
        with log_path.open("ab") as lf:
            lf.write(f"\n===== [{datetime.now().isoformat(timespec='seconds')}] stage {name} =====\n".encode("utf-8"))
            lf.flush()
            proc = subprocess.run(full, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except OSError as e:
        log(f"FAIL {name}: could not start process: {e}")
        _write_status(name, "failed", {"error": str(e)})
        return False, time.time() - t0
    dt = time.time() - t0
    if rc != 0:
        log(f"FAIL {name} rc={rc} after {dt / 60:.1f}m (see {log_path.name})")
        _write_status(name, "failed", {"rc": rc, "elapsed_s": round(dt, 1)})
        return False, dt
    log(f"DONE {name} in {dt / 60:.1f}m")
    _write_status(name, "done", {"elapsed_s": round(dt, 1)})
    return True, dt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wait-pretrain", action="store_true", help="start by waiting for pretraining to finish")
    ap.add_argument("--from-stage", default=None, help="start at this stage (inclusive)")
    ap.add_argument("--only", default=None, help="run a single stage")
    ap.add_argument("--skip", default="", help="comma list of stages to skip")
    ap.add_argument("--tag", default="",
                    help="variant tag (e.g. e20, c16): isolates checkpoints, labels, STaR data and reports")
    ap.add_argument("--list", action="store_true", help="list stages and exit")
    ap.add_argument("--poll-s", type=float, default=30.0)
    args = ap.parse_args(argv)

    tag = (args.tag or "").strip()
    if tag:
        global REPORTS
        REPORTS = reports_dir_for(tag)
    stages = _stages(tag)
    names = [n for n, _ in stages]
    if args.list:
        for i, (n, cmd) in enumerate(stages):
            print(f"{i:2d}  {n:20s} {' '.join(Path(c).name if j == 0 else c for j, c in enumerate(cmd))}")
        return 0
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    start_idx = 0
    if args.only:
        if args.only not in names:
            raise SystemExit(f"unknown stage {args.only!r}; known: {names}")
        run = [(args.only, dict(stages)[args.only])]
    else:
        if args.from_stage:
            if args.from_stage not in names:
                raise SystemExit(f"unknown stage {args.from_stage!r}; known: {names}")
            start_idx = names.index(args.from_stage)
        run = stages[start_idx:]
    log_path = REPORTS / "pipeline.log"
    log = Logger(log_path)
    log(f"pipeline start: stages={[n for n, _ in run]} wait_pretrain={bool(args.wait_pretrain)} "
        f"tag={tag or '-'} skip={sorted(skip)}")
    t_all = time.time()
    for name, cmd in run:
        if name in skip:
            log(f"skip {name}")
            continue
        if name == "wait_pretrain":
            if not args.wait_pretrain:
                log("skip wait_pretrain (not requested; assuming pretraining is complete)")
                continue
            pretrain_dir = CKPTS / (f"pretrain_{tag}" if tag else "pretrain")
            ok = wait_pretrain(log, poll_s=args.poll_s, reports_dir=REPORTS, pretrain_dir=pretrain_dir)
            dt = 0.0
        else:
            ok, dt = run_stage(name, cmd, log, log_path)
        if not ok:
            log(f"pipeline stopped at stage {name}")
            return 1
    total = (time.time() - t_all) / 60
    log(f"pipeline finished all stages in {total:.1f}m")
    _write_status("pipeline", "done", {"elapsed_min": round(total, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
