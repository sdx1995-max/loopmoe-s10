"""Run the staged variant campaign: ``e20`` (20 experts, d_ff=1024) then ``c16``
(16 experts, d_ff=512 baseline), one after the other on the single GPU.

Per variant:
  1. launch ``scripts/train_pretrain.py`` in the background with stdout/stderr
     redirected to ``reports_<tag>/pretrain_train.log`` / ``.err.log`` and the pid
     written to ``reports_<tag>/pretrain.pid``;
  2. run ``scripts/run_pipeline.py --tag <tag> --wait-pretrain`` (waits for the
     pretraining run, then runs eval → SFT → eval → agent eval → STaR r1 → eval →
     STaR r2 → eval → agent eval → GSM8K self-consistency → soup → dashboard);
  3. stop the campaign if any stage fails; otherwise continue with the next variant.

The expansion parameters for ``e20`` (donors, router noise, gate pass) are read
from ``reports_e20/expand_gate.json`` written by ``scripts/expand_gate.py``.

Usage::

    python scripts/run_campaign.py                 # both variants
    python scripts/run_campaign.py --variants c16  # only the baseline
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PY = sys.executable
CAMPAIGN_LOG = ROOT / "reports_campaign.log"

PRETRAIN_TOTAL_TOKENS = 500_000_000
COMMON_PRETRAIN_ARGS = [
    "--seq-schedule", "1024",
    "--micro-batch", "4",
    "--grad-accum", "2",
    "--lr", "3e-4",
    "--total-tokens", str(PRETRAIN_TOTAL_TOKENS),
    "--seed", "1337",
    "--ema-decay", "0.999",
    "--ckpt-every", "1000",
    "--keep-ckpts", "3",
]
V2_MANIFEST = str(ROOT / "data" / "shards" / "pretrain_v2" / "manifest.json")


def log(msg: str) -> None:
    line = f"[campaign {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with CAMPAIGN_LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _e20_pretrain_args() -> List[str]:
    gate_path = ROOT / "reports_e20" / "expand_gate.json"
    if not gate_path.exists():
        raise SystemExit(f"missing {gate_path}; run scripts/expand_gate.py first")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not gate.get("gate_passed"):
        raise SystemExit("expansion gate did not pass; refusing to launch e20")
    donors = ",".join(str(d) for d in gate["donors"])
    return [
        str(SCRIPTS / "train_pretrain.py"),
        "--config", "main_run_e20_wide",
        "--expand-from", str(ROOT / "checkpoints" / "pretrain" / "latest.pt"),
        "--donors", donors,
        "--expert-noise", str(gate.get("expert_noise", 0.002)),
        "--router-noise", str(gate.get("router_noise_selected", 0.005)),
        "--manifest", V2_MANIFEST,
        "--ckpt-dir", str(ROOT / "checkpoints" / "pretrain_e20"),
        "--reports-dir", str(ROOT / "reports_e20"),
        *COMMON_PRETRAIN_ARGS,
    ]


def _c16_pretrain_args() -> List[str]:
    return [
        str(SCRIPTS / "train_pretrain.py"),
        "--config", "main_run",
        "--init-from", str(ROOT / "checkpoints" / "pretrain" / "latest.pt"),
        "--manifest", V2_MANIFEST,
        "--ckpt-dir", str(ROOT / "checkpoints" / "pretrain_c16"),
        "--reports-dir", str(ROOT / "reports_c16"),
        *COMMON_PRETRAIN_ARGS,
    ]


VARIANTS = {
    "e20": {
        "reports": ROOT / "reports_e20",
        "ckpt_dir": ROOT / "checkpoints" / "pretrain_e20",
        "pretrain_args": _e20_pretrain_args,
    },
    "c16": {
        "reports": ROOT / "reports_c16",
        "ckpt_dir": ROOT / "checkpoints" / "pretrain_c16",
        "pretrain_args": _c16_pretrain_args,
    },
}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=30,
        ).stdout
        return str(pid) in out
    except Exception:  # noqa: BLE001
        return False


def _pipeline_done(reports: Path) -> bool:
    st = reports / "pipeline_status.json"
    if not st.exists():
        return False
    try:
        d = json.loads(st.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return d.get("stage") == "pipeline" and d.get("state") == "done"


def run_variant(tag: str) -> bool:
    spec = VARIANTS[tag]
    reports: Path = spec["reports"]
    reports.mkdir(parents=True, exist_ok=True)
    if _pipeline_done(reports):
        log(f"{tag}: already completed (pipeline done) — skipping")
        return True

    pid_file = reports / "pretrain.pid"
    log_file = reports / "pretrain_train.log"
    err_file = reports / "pretrain_train.err.log"
    pid = -1
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid = -1
    if pid > 0 and _pid_alive(pid) and not (spec["ckpt_dir"] / "latest.pt").exists():
        log(f"{tag}: pretraining already running (pid {pid})")
    elif (spec["ckpt_dir"] / "latest.pt").exists() and (reports / "train_log.jsonl").exists() and \
            "[pretrain] done" in (log_file.read_text(encoding="utf-8", errors="replace")[-4000:] if log_file.exists() else ""):
        log(f"{tag}: pretraining already finished — running pipeline")
    else:
        args = spec["pretrain_args"]()
        cmd = [PY, "-X", "utf8", "-u", *args]
        log(f"{tag}: launching pretraining ({' '.join(args[:6])} ...)")
        out_f = log_file.open("wb")
        err_f = err_file.open("wb")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=out_f, stderr=err_f)
        pid_file.write_text(str(proc.pid), encoding="utf-8")
        log(f"{tag}: pretraining pid {proc.pid}")

    t0 = time.time()
    pipe_cmd = [PY, "-X", "utf8", "-u", str(SCRIPTS / "run_pipeline.py"), "--tag", tag, "--wait-pretrain"]
    log(f"{tag}: running pipeline (waits for pretraining)")
    rc = subprocess.run(pipe_cmd, cwd=str(ROOT)).returncode
    dt_h = (time.time() - t0) / 3600.0
    if rc != 0:
        log(f"{tag}: pipeline FAILED (rc={rc}) after {dt_h:.1f}h — campaign stopped")
        return False
    log(f"{tag}: pipeline finished in {dt_h:.2f}h")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="e20,c16", help="comma list of variants to run in order")
    args = ap.parse_args(argv)
    tags = [t.strip() for t in args.variants.split(",") if t.strip()]
    unknown = [t for t in tags if t not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; known: {sorted(VARIANTS)}")
    log(f"campaign start: variants={tags}")
    ok = True
    for tag in tags:
        ok = run_variant(tag)
        if not ok:
            break
    log(f"campaign finished: {'all variants ok' if ok else 'stopped on failure'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
