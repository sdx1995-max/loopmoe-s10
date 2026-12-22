"""Tests for scripts/run_pipeline.py (no GPU, no real training)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_pipeline as rp  # noqa: E402


def test_stage_list_and_commands():
    stages = rp._stages()
    names = [n for n, _ in stages]
    assert names[0] == "wait_pretrain" and names[-1] == "dashboard"
    for expected in ("eval_pretrain", "train_sft", "eval_sft", "star_r1", "star_r2",
                     "eval_star_r2", "eval_agent_star_r2", "eval_star_r2_sc", "soup"):
        assert expected in names
    assert len(names) == len(set(names))
    for name, cmd in stages:
        if name == "wait_pretrain":
            assert cmd == []
            continue
        assert cmd, name
        script = Path(cmd[0])
        assert script.exists(), f"missing script for stage {name}: {script}"
        assert script.suffix == ".py"
    by_name = dict(stages)
    assert "--loop-ablation" in by_name["eval_pretrain"]
    assert "--gsm8k-sc" in by_name["eval_star_r2_sc"]
    assert "--soup-ckpts" in by_name["soup"]
    # --list prints the stages and exits
    assert rp.main(["--list"]) == 0


def test_pid_alive_and_done_detection(tmp_path, monkeypatch):
    assert rp._pid_alive(os.getpid()) is True
    assert rp._pid_alive(-1) is False
    assert rp._pid_alive(0) is False
    # dead pid: find one that's definitely not running (very large on Windows)
    if os.name == "nt":
        assert rp._pid_alive(999999) is False

    rep = tmp_path / "reports"
    ck = tmp_path / "checkpoints" / "pretrain"
    rep.mkdir(parents=True)
    ck.mkdir(parents=True)
    monkeypatch.setattr(rp, "REPORTS", rep)
    monkeypatch.setattr(rp, "CKPTS", tmp_path / "checkpoints")
    msgs = []
    log = msgs.append

    # not done yet and no pid file + stale log -> abort
    (rep / "pretrain_train.log").write_text("[pretrain] step    10/100 tok 0.1M\n", encoding="utf-8")
    old = time.time() - 3600
    os.utime(rep / "pretrain_train.log", (old, old))
    t0 = time.time()
    assert rp.wait_pretrain(log, poll_s=0.05) is False
    assert time.time() - t0 < 10
    assert any("not running" in m for m in msgs)

    # pid file with a dead pid -> abort even if the log looks fresh
    (rep / "pretrain.pid").write_text("999999", encoding="utf-8")
    (rep / "pretrain_train.log").write_text("[pretrain] step    12/100 tok 0.1M\n", encoding="utf-8")
    assert rp.wait_pretrain(log, poll_s=0.05) is False

    # done line present but checkpoint missing -> False
    (rep / "pretrain_train.log").write_text("[pretrain] step   100/100 tok 500M\n[pretrain] done: step 100\n", encoding="utf-8")
    assert rp.wait_pretrain(log, poll_s=0.05) is False
    assert any("missing" in m for m in msgs)

    # done + checkpoint present -> True
    (ck / "latest.pt").write_bytes(b"stub")
    assert rp.wait_pretrain(log, poll_s=0.05) is True


def test_run_stage_logs_and_returns(tmp_path, monkeypatch):
    rep = tmp_path / "reports"
    rep.mkdir()
    monkeypatch.setattr(rp, "REPORTS", rep)
    log_path = rep / "pipeline.log"
    log = rp.Logger(log_path)
    ok, dt = rp.run_stage("ok_stage", ["-c", "print('hello stage')"], log, log_path)
    assert ok is True and dt >= 0
    ok2, _ = rp.run_stage("bad_stage", ["-c", "import sys; sys.exit(3)"], log, log_path)
    assert ok2 is False
    text = log_path.read_text(encoding="utf-8")
    assert "START ok_stage" in text and "DONE ok_stage" in text and "FAIL bad_stage rc=3" in text
    assert "hello stage" in text
    st = json.loads((rep / "pipeline_status.json").read_text(encoding="utf-8"))
    assert st["stage"] == "bad_stage" and st["state"] == "failed"
    hist = (rep / "pipeline_history.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(hist) >= 3
