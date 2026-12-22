"""Tests for selective GRPO (loopmoe.grpo): verifiers, rewards, advantages,
prompt pool, logprobs and the tiny end-to-end loop.  CPU only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe import grpo  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def _tiny_cfg(**over) -> ModelConfig:
    base = dict(
        vocab_size=8192, d_model=32, n_heads=4, n_layers_per_loop=1, n_loops=1,
        d_ff=32, n_experts=4, top_k=2, n_shared=1, max_seq_len=256,
        grad_checkpoint=False,
    )
    base.update(over)
    return ModelConfig(**base)


def test_knights_verifier_structured():
    gold = "jack is a knave; mia is a knight"
    # reordered names and punctuation still accepted
    assert grpo.knights_match("Let me check...\nAnswer: Mia is a knight; Jack is a knave.", gold)
    assert grpo.knights_match("...\nAnswer: mia is a knight. jack is a knave.", gold)
    # wrong role rejected
    assert not grpo.knights_match("Answer: mia is a knave; jack is a knave", gold)
    # different name order but same mapping accepted, missing name rejected
    assert not grpo.knights_match("Answer: mia is a knight", gold)
    assert grpo.knights_match("Answer: mia is a knight; jack is a knave", gold)


def test_reward_for_binary_and_truncated():
    # logic_truth exact bits
    assert grpo.reward_for("logic_truth", "F = A\n0000 -> 0\nAnswer: 0001", "0001") == 1.0
    assert grpo.reward_for("logic_truth", "Answer: 0010", "0001") == 0.0
    # truncated always 0 even if text looks right
    assert grpo.reward_for("logic_truth", "Answer: 0001", "0001", truncated=True) == 0.0
    assert grpo.reward_for("code_output", "", "5", truncated=False) == 0.0
    # code_output numeric
    assert grpo.reward_for("code_output", "Trace...\nAnswer: 106", "106") == 1.0
    # knights via structured verifier
    assert grpo.reward_for("logic_knights", "Answer: bob is a knight; alice is a knave",
                           "alice is a knave; bob is a knight") == 1.0
    assert grpo.reward_for("logic_knights", "Answer: bob is a knight; alice is a knight",
                           "alice is a knave; bob is a knight") == 0.0


def test_group_advantages():
    assert grpo.group_advantages([0.0, 0.0, 0.0]) is None
    assert grpo.group_advantages([1.0, 1.0]) is None
    a = grpo.group_advantages([1.0, 0.0, 0.0, 0.0])
    assert a is not None and abs(sum(a)) < 1e-5
    assert a[0] > 0 > a[1]
    m = sum(x * x for x in a) / len(a)
    assert abs(m - 1.0) < 1e-3


def test_prompt_pool_and_config_serialization():
    cfg = grpo.GRPOConfig(seed=7, prompt_max_tokens=220)
    json.dumps(cfg.to_dict())  # tuple fields serialize cleanly
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    pool = grpo.PromptPool(tok, cfg)
    cats = set()
    for _ in range(12):
        p = pool.sample()
        cats.add(p["category"])
        assert p["prompt"].startswith("### Instruction:")
        assert 0 < len(p["prompt_ids"]) <= cfg.prompt_max_tokens
        assert p["difficulty"] in ("medium", "hard")
        assert p["gold"]
    assert cats <= {"logic_truth", "logic_knights", "code_output"}


def test_selective_trainable_and_logprobs():
    torch.manual_seed(0)
    m = LoopMoE(_tiny_cfg())
    sel = grpo.configure_trainable(m, expert_indices=(0, 2), routers=True)
    trainable_names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert sel["trainable_params"] == sum(p.numel() for n, p in m.named_parameters() if p.requires_grad)
    assert any(".experts.0." in n for n in trainable_names)
    assert any(".experts.2." in n for n in trainable_names)
    assert not any(".experts.1." in n or ".experts.3." in n for n in trainable_names)
    assert not any("token_emb" in n or "lm_head" in n for n in trainable_names)
    # logprobs shape + finite + grads only to trainable subset
    ids = torch.randint(0, 8192, (1, 16))
    lp, aux = grpo.sequence_completion_logprobs(m, ids, prompt_len=6)
    assert lp.shape == (10,) and torch.isfinite(lp).all()
    assert torch.isfinite(aux)
    (lp.mean() + 0.001 * aux).backward()
    for name, p in m.named_parameters():
        if ".experts.1." in name or ".experts.3." in name or "token_emb" in name:
            assert p.grad is None, name
    assert m.blocks[0].moe.router.weight.grad is not None
    assert any(p.grad is not None for p in m.blocks[0].moe.experts[0].parameters())


def test_tiny_grpo_train_smoke(tmp_path):
    torch.manual_seed(0)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    policy = LoopMoE(_tiny_cfg())
    ref = LoopMoE(_tiny_cfg())
    ref.load_state_dict(policy.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    cfg = grpo.GRPOConfig(
        group_size=2, max_new_tokens=2, prompts_per_batch=1, max_skip_attempts=2,
        ckpt_every=1, routing_every=1, seed=3, grad_checkpoint=False, use_autocast=False,
        expert_indices=(0, 2),
    )
    summary = grpo.grpo_train(
        policy, ref, tok, cfg, steps=1, ckpt_dir=tmp_path / "ck",
        reports_dir=tmp_path / "rep", device="cpu", log_name="g.jsonl", tag="t", verbose=False,
    )
    assert summary["steps"] == 1
    assert (tmp_path / "rep" / "g.jsonl").exists()
    assert (tmp_path / "rep" / "grpo_t.json").exists()
    rows = [json.loads(l) for l in (tmp_path / "rep" / "g.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 1 and rows[0]["step"] == 1
    assert (tmp_path / "ck" / "latest.pt").exists()

def test_hard70_mix_preset():
    from loopmoe import grpo
    m = grpo.MIX_PRESETS["hard70"]
    assert abs(sum(w for _, w, _ in m) - 1.0) < 1e-9
    hard = sum(w for _, w, d in m if d == ("hard",))
    assert abs(hard - 0.70) < 1e-9
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    pool = grpo.PromptPool(tok, grpo.GRPOConfig(seed=11, mix=m))
    for _ in range(6):
        p = pool.sample()
        assert p["difficulty"] in ("medium", "hard")
