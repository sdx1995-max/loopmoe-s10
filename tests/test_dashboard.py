"""Tests for the static dashboard exporter (scripts/export_dashboard.py)."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import export_dashboard as ed  # noqa: E402


def _w(path: Path, lines) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in lines:
            f.write((obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n")


@pytest.fixture()
def reports(tmp_path):
    _w(tmp_path / "train_log.jsonl", [
        {"event": "train", "step": 10, "tokens_seen": 81920, "progress": 0.0001, "seq_len": 256,
         "lr": 1e-5, "ce": 8.0, "aux": 1.7, "z": 8.0, "loss": 8.1, "loss_ema": 8.2,
         "tok_per_s": 26000.0, "elapsed_s": 3.0, "eta_s": 100.0,
         "domain_loss": {"english": 8.0, "code": 8.1, "math": 8.2, "logic": 8.3, "instruct": 8.4}},
        {"event": "train", "step": 50000, "tokens_seen": 400_000_000, "progress": 0.8, "seq_len": 512,
         "lr": 5e-4, "ce": 1.9, "aux": 1.1, "z": 1.6, "loss": 1.95, "loss_ema": float("nan"),
         "tok_per_s": 31000.0, "elapsed_s": 900.0, "eta_s": 200.0,
         "domain_loss": {"english": 2.1, "code": 1.9, "math": 1.8, "logic": 0.4, "instruct": 1.3}},
    ])
    _w(tmp_path / "mixture_history.jsonl", [
        {"event": "mixture_update", "step": 977, "tokens_seen": 8_000_000,
         "weights_before": {"english": 0.4, "code": 0.2, "math": 0.15, "logic": 0.15, "instruct": 0.1},
         "weights_after": {"english": 0.41, "code": 0.2, "math": 0.15, "logic": 0.14, "instruct": 0.1},
         "loss_ema": {"english": 4.0, "code": 3.8, "math": 3.5, "logic": 1.9, "instruct": 3.0}},
        {"event": "mixture_update", "step": 2000, "tokens_seen": 16_000_000,
         "weights_before": {"english": 0.41, "code": 0.2, "math": 0.15, "logic": 0.14, "instruct": 0.1},
         "weights_after": {"english": 0.5, "code": 0.21, "math": 0.15, "logic": 0.07, "instruct": 0.07},
         "loss_ema": {"english": 3.9, "code": 3.7, "math": 3.4, "logic": 2.0, "instruct": 2.9}},
    ])
    _w(tmp_path / "curriculum_history.jsonl", [
        {"event": "curriculum_probe", "step": 611, "tokens_seen": 5_000_000,
         "domains": {"english": {
             "weights_after": {"easy": 0.32, "medium": 0.34, "hard": 0.34},
             "accuracies": {"easy": 0.1, "medium": 0.0, "hard": 0.0}}}},
        {"event": "curriculum_probe", "step": 1832, "tokens_seen": 15_000_000,
         "domains": {"english": {
             "weights_after": {"easy": 0.30, "medium": 0.36, "hard": 0.34},
             "accuracies": {"easy": 0.2, "medium": 0.1, "hard": 0.05}}}},
    ])
    _w(tmp_path / "pretrain_train.log", [
        "[pretrain] step 1/10 tok 0.1M/500.0M ( 0.0%) seq 256 loss 8.0 ce 8.0 aux 1.7 z 8.0 | lr 1.5e-03 gn 0.5 | 26k tok/s | elapsed 0.1m eta 1m | dom e:8.0 c:8.0 m:8.0 l:0.0 i:0.0",
        "[probe] step 1221 tok 10.0M code:0.00/0.00/0.04 (4.8s)",
        "[mixture] step 977 tok 8.0M english=0.425 code=0.207",
        "[probe] step 2442 tok 20.0M logic:0.12/0.21/0.08 (4.9s)",
        "[probe] step 3052 tok 25.0M code:0.21/0.12/0.25 (4.3s)",
    ])
    ev = {
        "label": "sft", "time_utc": "2026-12-19T00:00:00+00:00", "total_elapsed_s": 12.5,
        "args": {"label": "sft"},
        "synthetic": {
            "kind": "sft", "step": 1234, "tokens_seen": 700_000_000, "use_ema": True, "n_loops": 3,
            "synthetic": {
                "overall": {"correct": 60, "total": 120, "acc": 0.5},
                "domains": {
                    d: {"easy": {"correct": 8, "total": 8, "acc": 1.0},
                        "medium": {"correct": 4, "total": 8, "acc": 0.5},
                        "hard": {"correct": 0, "total": 8, "acc": 0.0},
                        "overall": {"correct": 12, "total": 24, "acc": 0.5},
                        "by_category": {"c1": {"correct": 1, "total": 2, "acc": 0.5}}}
                    for d in ("english", "code", "math", "logic", "instruct")
                },
            },
        },
        "loop_ablation": {"original_n_loops": 3, "loops": {
            "1": {"overall": {"acc": 0.2}, "domains": {"math": {"overall": {"acc": 0.1}}}},
            "2": {"overall": {"acc": 0.35}, "domains": {"math": {"overall": {"acc": 0.3}}}},
            "3": {"overall": {"acc": 0.5}, "domains": {"math": {"overall": {"acc": 0.5}}}},
        }},
        "gsm8k": {"mode": "greedy", "examples": 100, "correct": 23, "acc": 0.23},
        "gsm8k_self_consistency": {"k": 5, "examples": 100, "first_correct": 23, "vote_correct": 31,
                                   "first_acc": 0.23, "vote_acc": 0.31},
    }
    _w(tmp_path / "eval_sft.json", [ev])
    _w(tmp_path / "star_r1.json", [{
        "round": 1, "seed": 11, "accepted_traces": 50, "accepted_hints": 10, "elapsed_s": 300.0,
        "rejection_stats": {"prompts": 100, "accepted_prompts": 60, "solve_rate": 0.6,
                            "by_domain": {"math": {"prompts": 40, "solved_prompts": 20, "solve_rate": 0.5},
                                          "logic": {"prompts": 30, "solved_prompts": 24, "solve_rate": 0.8}}},
        "merge": {"total": 1200, "replay": 500, "star": 700},
    }])
    _w(tmp_path / "sft_log.jsonl", [
        {"event": "sft", "step": 1, "total_steps": 2, "epoch": 1, "loss": 3.0, "ce": 2.9},
        {"event": "sft", "step": 2, "total_steps": 2, "epoch": 1, "loss": 2.0, "ce": 1.9},
    ])
    return tmp_path


def test_collect_pretrain_and_probe_parse(reports):
    pt = ed.collect_pretrain(reports)
    s = pt["summary"]
    assert s["step"] == 50000 and s["tokens_seen"] == 400_000_000
    assert s["points"] == 2 and s["seq_len"] == 512
    # best EMA loss ignores the NaN row
    assert s["best_loss"] == 8.2 and s["best_step"] == 10
    assert len(pt["curve"]["loss_ema"]) == 2
    assert pt["mixture"]["count"] == 2
    assert pt["curriculum"]["probes"] == 2
    assert set(pt["curriculum"]["domains"]) == {"english"}
    assert pt["curriculum"]["domains"]["english"]["latest_acc"]["easy"] == 0.2
    assert set(pt["probes"]) == {"code", "logic"}
    # code has two probes averaged across buckets: (0+0+0.04)/3 and (0.21+0.12+0.25)/3
    code = pt["probes"]["code"]
    assert len(code["tokens"]) == 2
    assert abs(code["acc"][0] - 0.04 / 3) < 1e-9
    assert abs(code["acc"][1] - (0.21 + 0.12 + 0.25) / 3) < 1e-9


def test_collect_eval_star_sft(reports):
    evs = ed.collect_evals(reports)
    assert len(evs) == 1
    e = evs[0]
    assert e["label"] == "sft" and e["overall"] == 0.5 and e["step"] == 1234
    assert e["domains"]["math"]["acc"] == 0.5 and e["domains"]["math"]["buckets"]["hard"] == 0.0
    assert [k for k in e["loop_ablation"]] == ["1", "2", "3"]
    assert e["loop_ablation"]["1"]["overall"] == 0.2 and e["loop_ablation"]["2"]["domains"]["math"] == 0.3
    assert e["gsm8k"]["correct"] == 23 and e["gsm8k_sc"]["vote_acc"] == 0.31
    star = ed.collect_star(reports)
    assert len(star) == 1 and star[0]["solve_rate"] == 0.6 and star[0]["merge"]["total"] == 1200
    sft = ed.collect_sft_logs(reports)
    assert len(sft) == 1 and sft[0]["final_loss"] == 2.0 and sft[0]["best_loss"] == 2.0


def test_render_html_finite_json_and_sections(reports):
    payload = ed.build_payload(reports, routing=None)
    payload["pretrain"]["curve"]["loss"][0] = float("nan")  # force a non-finite value in
    html = ed.render_html(payload)
    assert "NaN" not in html and "Infinity" not in html
    m = re.search(r'<script id="payload" type="application/json">(.*?)</script>', html, re.S)
    assert m is not None
    data = json.loads(m.group(1))  # strict JSON parse in Python
    assert data["pretrain"]["curve"]["loss"][0] is None
    for needle in ("sectionPretrain", "sectionEvals", "sectionRouting", "LoopMoE Dashboard",
                   "Held-out evaluation", "Adaptive mixture weights"):
        assert needle in html
    assert len(html) > 20_000


def test_collect_agent_evals(tmp_path):
    rep = {
        "label": "star_r2", "time_utc": "2026-12-19T01:00:00+00:00", "checkpoint": "checkpoints/star_r2/latest.pt",
        "kind": "sft", "step": 3000, "domains": ["math"], "tasks": 24, "tasks_per_bucket": 8, "seed": 90210,
        "modes": {
            "plain_greedy": {"acc": 0.25, "correct": 6, "total": 24, "by_bucket": {"easy": 0.5, "medium": 0.25, "hard": 0.0},
                             "planned_rate": 0.0, "tool_call_rate": 0.0, "elapsed_s": 10.0},
            "agent_greedy": {"acc": 0.75, "correct": 18, "total": 24, "by_bucket": {"easy": 1.0, "medium": 0.75, "hard": 0.5},
                             "planned_rate": 0.9, "tool_call_rate": 0.9, "elapsed_s": 20.0},
        },
    }
    (tmp_path / "agent_eval_star_r2.json").write_text(json.dumps(rep), encoding="utf-8")
    (tmp_path / "agent_eval_bad.json").write_text("{not json", encoding="utf-8")
    got = ed.collect_agent_evals(tmp_path)
    assert len(got) == 1
    g = got[0]
    assert g["label"] == "star_r2" and g["tasks"] == 24 and g["tasks_per_bucket"] == 8
    assert g["modes"]["agent_greedy"]["acc"] == 0.75 and g["modes"]["agent_greedy"]["by_bucket"]["hard"] == 0.5
    assert g["modes"]["plain_greedy"]["tool_call_rate"] == 0.0


def test_finite_json_helper():
    assert ed._finite_json({"a": float("nan"), "b": [1.5, float("inf")]}) == {"a": None, "b": [1.5, None]}
    assert math.isfinite(1.0)
