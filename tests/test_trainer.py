import json
from pathlib import Path

import numpy as np
import pytest
import torch

from loopmoe.adaptive import AdaptiveCurriculum, AdaptiveMixture
from loopmoe.config import ModelConfig
from loopmoe.data import PretrainData, ShardWriter, build_manifest
from loopmoe.model import LoopMoE
from loopmoe.trainer import (
    Trainer,
    TrainConfig,
    effective_micro_batch,
    planned_total_steps,
    seq_len_for_progress,
)


class TinyTok:
    """One-token encoder, constant decoder returning a valid answer marker."""

    def __init__(self, vocab_size=128, reply="#### 42"):
        self.vocab_size = vocab_size - 3
        self.total_vocab_size = vocab_size
        self.pad_id = 0
        self.eos_id = vocab_size - 1
        self.bos_id = vocab_size - 2
        self.reply = reply

    def encode(self, text, add_bos=False, add_eos=False):
        return [((len(text) % 30) + 1)]

    def decode(self, ids, skip_special=False):
        return self.reply


def _toy_model_cfg(max_seq_len=64):
    return ModelConfig(
        vocab_size=128,
        d_model=32,
        n_heads=4,
        n_layers_per_loop=1,
        n_loops=2,
        d_ff=32,
        n_experts=4,
        top_k=2,
        n_shared=1,
        max_seq_len=max_seq_len,
        grad_checkpoint=False,
    )


def _make_manifest(shards_dir: Path, domains=("math", "logic")) -> Path:
    shards_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    rng = np.random.default_rng(0)
    for di, dom in enumerate(domains):
        base = 10 + di * 10
        for j, name in enumerate([f"{dom}_real_a", f"{dom}_real_b"]):
            w = ShardWriter(shards_dir, name, shard_tokens=2000)
            w.write(np.full(300, base + j, dtype=np.uint16))
            files, n = w.close()
            records[name] = {"domain": dom, "kind": "real", "files": files, "n_tokens": n, "share": 0.5}
        for bucket in ("easy", "medium", "hard"):
            name = f"synth_{dom}_{bucket}"
            w = ShardWriter(shards_dir, name, shard_tokens=2000)
            arr = rng.integers(1, 60, size=300).astype(np.uint16)
            w.write(arr)
            files, n = w.close()
            records[name] = {"domain": dom, "kind": "synth", "bucket": bucket, "files": files, "n_tokens": n}
    meta = {d: {"synth_share": 0.5} for d in domains}
    manifest = build_manifest(
        shards_dir, records, meta, eos_id=120, pad_id=121, bos_id=122, vocab_size=128
    )
    p = shards_dir / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    return p


def _toy_cfg(**kw):
    base = dict(
        total_tokens=256,
        seq_schedule=((0.0, 16),),
        micro_batch=2,
        grad_accum=2,
        lr=2e-3,
        warmup_frac=0.25,
        stable_frac=0.5,
        min_lr_frac=0.1,
        ema_decay=0.9,
        log_every_steps=2,
        ckpt_every_steps=2,
        keep_checkpoints=1,
        domain_loss_every_steps=1,
        mixture_update_tokens=128,
        probe_every_tokens=128,
        probe_domains_per_probe=1,
        probe_tasks_per_bucket=2,
        probe_max_new_tokens=4,
        probe_max_prompt_tokens=8,
        probe_batch_size=2,
        probe_seed=7,
        seed=42,
        use_autocast=False,
    )
    base.update(kw)
    return TrainConfig(**base)


def _build_trainer(manifest: Path, out_dir: Path) -> Trainer:
    data = PretrainData(manifest, domain_weights={"math": 0.4, "logic": 0.6})
    torch.manual_seed(0)
    model = LoopMoE(_toy_model_cfg())
    mixture = AdaptiveMixture(
        domains=["math", "logic"],
        initial_weights={"math": 0.4, "logic": 0.6},
        floor=0.05,
        ceiling=0.8,
    )
    curriculum = AdaptiveCurriculum(domains=["math"])
    return Trainer(
        model,
        data,
        _toy_cfg(),
        out_dir=out_dir,
        tokenizer=TinyTok(),
        curriculum=curriculum,
        mixture=mixture,
        device="cpu",
    )


def _read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_schedule_helpers():
    sched = ((0.0, 256), (0.5, 512), (0.75, 1024))
    # Adaptive micro-batching keeps tokens/step constant at 16*2*256 = 8192.
    assert planned_total_steps(500_000_000, 16, 2, sched) == 61035
    assert effective_micro_batch(16, 256, 256) == 16
    assert effective_micro_batch(16, 512, 256) == 8
    assert effective_micro_batch(16, 1024, 256) == 4
    assert effective_micro_batch(2, 32, 16) == 1
    assert effective_micro_batch(2, 64, 16) == 1
    assert seq_len_for_progress(0.0, sched) == 256
    assert seq_len_for_progress(0.499, sched) == 256
    assert seq_len_for_progress(0.5, sched) == 512
    assert seq_len_for_progress(0.749, sched) == 512
    assert seq_len_for_progress(0.75, sched) == 1024
    assert seq_len_for_progress(1.0, sched) == 1024


def test_trainer_runs_and_writes_outputs(tmp_path):
    manifest = _make_manifest(tmp_path / "shards")
    trainer = _build_trainer(manifest, tmp_path / "run")
    assert trainer.total_steps == 4
    init_state = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    trainer.train()

    assert trainer.step == 4 and trainer.tokens_seen == 256
    latest = tmp_path / "run" / "checkpoints" / "latest.pt"
    assert latest.exists()
    state = torch.load(latest, map_location="cpu", weights_only=False)
    assert state["step"] == 4 and state["tokens_seen"] == 256
    assert state["model_config"]["vocab_size"] == 128
    assert state["ema"] is not None
    assert state["curriculum"]["weights"]["math"]
    assert state["mixture"]["weights"]["logic"]

    # rolling archives keep only the last `keep_checkpoints` file
    archive_names = sorted(p.name for p in (tmp_path / "run" / "checkpoints").glob("ckpt_*.pt"))
    assert archive_names == ["ckpt_0000004.pt"]

    logs = _read_jsonl(tmp_path / "run" / "reports" / "train_log.jsonl")
    assert [r["step"] for r in logs] == [2, 4]
    assert [r["tokens_seen"] for r in logs] == [128, 256]
    for rec in logs:
        assert np.isfinite(rec["loss"]) and np.isfinite(rec["ce"]) and np.isfinite(rec["grad_norm"])
        assert rec["seq_len"] == 16
        assert set(rec["domain_loss"]) <= {"math", "logic"}
        assert rec["lr"] > 0
    assert logs[0]["progress"] == pytest.approx(0.5)
    # LR decays over steps: step 1 warmup 0.25, steps 2.. decay
    assert logs[0]["lr"] > logs[1]["lr"]

    mix_hist = _read_jsonl(tmp_path / "run" / "reports" / "mixture_history.jsonl")
    assert [r["step"] for r in mix_hist] == [2, 4]
    assert all(r["updated"] for r in mix_hist)
    assert sum(trainer.mixture.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert trainer.data.domain_weights == pytest.approx(trainer.mixture.weights)

    cur_hist = _read_jsonl(tmp_path / "run" / "reports" / "curriculum_history.jsonl")
    assert [r["step"] for r in cur_hist] == [2, 4]
    for rec in cur_hist:
        d = rec["domains"]["math"]
        assert set(d["accuracies"]) == {"easy", "medium", "hard"}
        assert d["total"] == {"easy": 2, "medium": 2, "hard": 2}
        assert sum(d["weights_after"].values()) == pytest.approx(1.0, abs=1e-9)
        assert rec["probe_seconds"] >= 0
    assert trainer.data.bucket_weights["math"] == pytest.approx(trainer.curriculum.weights["math"])

    # weights actually changed
    changed = any(
        not torch.equal(init_state[k], trainer.model.state_dict()[k]) for k in init_state
    )
    assert changed
    # EMA shadow tracks the model
    assert trainer.ema is not None and trainer.ema.num_updates == 4


def test_trainer_resume_matches_uninterrupted(tmp_path):
    manifest = _make_manifest(tmp_path / "shards")
    # run A: uninterrupted 4 steps
    tr_a = _build_trainer(manifest, tmp_path / "run_a")
    tr_a.train()
    assert tr_a.step == 4 and tr_a.tokens_seen == 256

    # run B: 2 steps, then resume in a fresh Trainer
    tr_b1 = _build_trainer(manifest, tmp_path / "run_b")
    tr_b1.train(max_steps=2)
    assert tr_b1.step == 2 and tr_b1.tokens_seen == 128
    tr_b2 = _build_trainer(manifest, tmp_path / "run_b")
    assert tr_b2.step == 0
    assert tr_b2.try_resume("auto") is True
    assert tr_b2.step == 2 and tr_b2.tokens_seen == 128
    assert tr_b2.try_resume("none") is False
    tr_b2.train(max_steps=4)
    assert tr_b2.step == 4 and tr_b2.tokens_seen == 256

    sd_a = tr_a.model.state_dict()
    sd_b = tr_b2.model.state_dict()
    for k in sd_a:
        assert torch.allclose(sd_a[k], sd_b[k], atol=1e-5, rtol=1e-4), k
    for d in ("math", "logic"):
        assert tr_a.mixture.weights[d] == pytest.approx(tr_b2.mixture.weights[d], abs=1e-6)
    for b in ("easy", "medium", "hard"):
        assert tr_a.curriculum.weights["math"][b] == pytest.approx(
            tr_b2.curriculum.weights["math"][b], abs=1e-6
        )


def test_trainer_sequence_curriculum_switch(tmp_path):
    manifest = _make_manifest(tmp_path / "shards")
    data = PretrainData(manifest, domain_weights={"math": 0.5, "logic": 0.5})
    torch.manual_seed(0)
    model = LoopMoE(_toy_model_cfg())
    cfg = _toy_cfg(
        total_tokens=256,
        seq_schedule=((0.0, 16), (0.5, 32)),
        micro_batch=2,
        grad_accum=1,
        log_every_steps=1,
        ckpt_every_steps=0,
        mixture_update_tokens=0,
        probe_every_tokens=0,
        ema_decay=0.0,
        domain_loss_every_steps=1,
    )
    trainer = Trainer(model, data, cfg, out_dir=tmp_path / "run", device="cpu")
    # 4 steps at seq 16 (eff batch 2 -> 32 tok/step) -> 128 tokens (50%);
    # then seq 32 shrinks the batch to 1 so each step is still 32 tokens.
    assert trainer.total_steps == 8
    assert trainer.current_micro_batch(16) == 2 and trainer.current_micro_batch(32) == 1
    trainer.train(max_steps=6)
    logs = _read_jsonl(tmp_path / "run" / "reports" / "train_log.jsonl")
    assert [r["seq_len"] for r in logs] == [16, 16, 16, 16, 32, 32]
    assert [r["micro_batch"] for r in logs] == [2, 2, 2, 2, 1, 1]
    assert logs[3]["tokens_seen"] == 128 and logs[4]["tokens_seen"] == 160
    assert trainer.ema is None
    assert trainer.mixture is None and trainer.curriculum is None
