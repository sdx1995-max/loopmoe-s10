import math
from pathlib import Path

import pytest
import torch

from loopmoe.adaptive import (
    AdaptiveCurriculum,
    AdaptiveMixture,
    ProbeTask,
    build_probe_bank,
    clamp_normalize,
    exact_match,
    extract_answer,
    normalize_answer,
    probe_domain,
)
from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE
from loopmoe.plan import DIFFICULTY_BUCKETS
from loopmoe.synthetic import registry


# ----------------------------------------------------------------- answers
@pytest.mark.parametrize(
    "text,gold",
    [
        ("Step 1 (ones): 7 + 8 = 15. Write 5, carry 1.\n#### 25", "25"),
        ("Some work.\nAnswer: 55", "55"),
        ("Answer: She goes to school.", "she goes to school"),
        ("#### -5", "-5"),
        ("#### 25.", "25"),
        ("Answer: Positive", "positive"),
        ("Final line only", "final line only"),
        ("#### 123 and extra words", "123 and extra words"),
    ],
)
def test_extract_answer_formats(text, gold):
    assert extract_answer(text) == gold


def test_exact_match_and_normalize():
    assert exact_match("  Positive. ", "positive")
    assert normalize_answer(" A   b\tc. ") == "a b c"
    assert not exact_match("25", "26")
    assert exact_match("0123", "0123")


# ----------------------------------------------------------------- simplex
def test_clamp_normalize_bounds_and_sum():
    out = clamp_normalize({"a": 0.7, "b": 0.2, "c": 0.1}, 0.05, 0.6)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-9)
    assert out["a"] == pytest.approx(0.6, abs=1e-9)
    assert all(0.05 - 1e-12 <= v <= 0.6 + 1e-12 for v in out.values())
    # corner weights with a cap
    out = clamp_normalize({"a": 1.0, "b": 0.0, "c": 0.0}, 0.05, 0.80)
    assert out["a"] == pytest.approx(0.80, abs=1e-9)
    assert out["b"] == pytest.approx(0.10, abs=1e-9)
    assert out["c"] == pytest.approx(0.10, abs=1e-9)
    # all-zero / negative weights fall back to uniform
    out = clamp_normalize({"a": 0.0, "b": -1.0}, 0.05, 0.9)
    assert out == pytest.approx({"a": 0.5, "b": 0.5})
    # degenerate floor/cap infeasible -> uniform within feasible
    out = clamp_normalize({"a": 0.9, "b": 0.1}, 0.7, 0.9)
    assert out == pytest.approx({"a": 0.5, "b": 0.5}, abs=1e-9)


# -------------------------------------------------------------- curriculum
def test_adaptive_curriculum_update_and_promotion():
    cur = AdaptiveCurriculum(domains=["math"], ema=0.5)
    # scores: easy 0.95 (score ~0.26), medium 0.65 (1.05), hard 0.1 (0.055)
    res1 = cur.update_domain("math", {"easy": 0.95, "medium": 0.65, "hard": 0.10})
    assert res1["promoted"] == {"easy": False, "medium": False, "hard": False}
    assert res1["streaks"]["easy"] == 1
    w1 = cur.bucket_weights("math")
    assert sum(w1.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(0.05 - 1e-12 <= v <= 0.80 + 1e-12 for v in w1.values())
    assert w1["medium"] > w1["easy"] > w1["hard"]
    # hard accuracy 0.65 should beat easy 0.95 and hard 0.10 strongly
    # second consecutive high accuracy on easy promotes it (score * 0.5)
    res2 = cur.update_domain("math", {"easy": 0.95, "medium": 0.65, "hard": 0.10})
    assert res2["promoted"]["easy"] is True
    assert res2["scores"]["easy"] == pytest.approx(cur.score(0.95) * 0.5, rel=1e-9)
    w2 = cur.bucket_weights("math")
    assert w2["easy"] < w1["easy"]
    assert w2["medium"] > w1["medium"]
    assert sum(w2.values()) == pytest.approx(1.0, abs=1e-9)
    # a drop resets the streak and removes promotion
    res3 = cur.update_domain("math", {"easy": 0.80, "medium": 0.65, "hard": 0.10})
    assert res3["promoted"]["easy"] is False
    assert res3["streaks"]["easy"] == 0
    # state roundtrip
    st = cur.state_dict()
    cur2 = AdaptiveCurriculum(domains=["math"])
    cur2.load_state_dict(st)
    assert cur2.bucket_weights("math") == pytest.approx(cur.bucket_weights("math"))
    assert cur2.streaks == cur.streaks
    assert cur2.probe_counts["math"] == 3


def test_adaptive_curriculum_unknown_domain_and_unknown_bucket():
    cur = AdaptiveCurriculum(domains=["logic"])
    with pytest.raises(KeyError):
        cur.update_domain("math", {"easy": 1.0})
    # missing accuracy defaults to zero
    res = cur.update_domain("logic", {})
    assert res["accuracies"] == {"easy": 0.0, "medium": 0.0, "hard": 0.0}


# ----------------------------------------------------------------- mixture
def test_adaptive_mixture_requires_all_domains():
    mix = AdaptiveMixture(domains=["a", "b"])
    res = mix.update({"a": 2.0, "b": None})
    assert res["updated"] is False
    assert mix.weights == pytest.approx({"a": 0.5, "b": 0.5}) or abs(sum(mix.weights.values()) - 1) < 1e-9


def test_adaptive_mixture_shifts_toward_higher_loss_and_respects_clamps():
    mix = AdaptiveMixture(
        domains=["a", "b", "c"],
        initial_weights={"a": 0.34, "b": 0.33, "c": 0.33},
        loss_ema_decay=0.5,
        strength=0.6,
        weight_ema=0.5,
        max_step=0.20,
        floor=0.05,
        ceiling=0.50,
    )
    old = dict(mix.weights)
    res = mix.update({"a": 3.0, "b": 1.5, "c": 1.5})
    assert res["updated"] is True
    new = dict(mix.weights)
    assert sum(new.values()) == pytest.approx(1.0, abs=1e-9)
    assert new["a"] > old["a"]
    for d in ["a", "b", "c"]:
        assert new[d] <= old[d] * 1.2 + 1e-9
        assert new[d] >= old[d] * 0.8 - 1e-9
        assert 0.05 - 1e-12 <= new[d] <= 0.50 + 1e-12
    # repeated updates with the same losses push 'a' to its ceiling
    for _ in range(80):
        mix.update({"a": 3.0, "b": 1.5, "c": 1.5})
    assert mix.weights["a"] == pytest.approx(0.50, abs=1e-6)
    assert sum(mix.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert min(mix.weights.values()) >= 0.05 - 1e-9
    # state roundtrip
    st = mix.state_dict()
    mix2 = AdaptiveMixture(domains=["a", "b", "c"], floor=0.05, ceiling=0.50)
    mix2.load_state_dict(st)
    assert mix2.weights == pytest.approx(mix.weights)
    assert mix2.loss_ema["a"] == pytest.approx(mix.loss_ema["a"])


def test_adaptive_mixture_ema_smooths_losses():
    mix = AdaptiveMixture(domains=["a", "b"], initial_weights={"a": 0.5, "b": 0.5}, loss_ema_decay=0.5)
    mix.update({"a": 4.0, "b": 1.0})
    assert mix.loss_ema == pytest.approx({"a": 4.0, "b": 1.0})
    mix.update({"a": 1.0, "b": 1.0})
    assert mix.loss_ema == pytest.approx({"a": 2.5, "b": 1.0})


# ------------------------------------------------------------------- probes
class FakeTokenizer:
    """Tiny fake: prompts encode to a couple of safe ids, decode is constant."""

    def __init__(self, vocab_size=128, reply="#### 42"):
        self.vocab_size = vocab_size - 3
        self.total_vocab_size = vocab_size
        self.pad_id = 0
        self.eos_id = vocab_size - 1
        self.bos_id = vocab_size - 2
        self.reply = reply

    def encode(self, text, add_bos=False, add_eos=False):
        return [(len(text) % 40) + 1, (sum(text.encode("utf-8")) % 40) + 1]

    def decode(self, ids, skip_special=False):
        return self.reply


def _tiny_model(max_seq_len=64):
    cfg = ModelConfig(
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
    torch.manual_seed(0)
    return LoopMoE(cfg)


def test_probe_domain_counts_and_restores_mode():
    model = _tiny_model()
    tok = FakeTokenizer()
    bank = {
        "easy": [
            ProbeTask("math", "easy", "math_add", "p", [1, 2, 3], "42"),
            ProbeTask("math", "easy", "math_add", "q", [4, 5], "7"),
        ],
        "easy_too_long": [ProbeTask("math", "easy_too_long", "x", "z", [1] * 50, "42")],
        "hard": [ProbeTask("math", "hard", "math_mul", "r", [1], "42")],
    }
    model.train()
    stats = probe_domain(
        model, tok, bank, max_prompt_tokens=20, max_new_tokens=4, batch_size=2,
        return_predictions=True, buckets=["easy", "hard"],
    )
    assert model.training  # restored
    assert stats["easy"]["total"] == 2
    assert stats["easy"]["correct"] == 1  # gold "42" matches fake reply, "7" doesn't
    assert stats["easy"]["acc"] == pytest.approx(0.5)
    assert stats["hard"]["total"] == 1 and stats["hard"]["acc"] == pytest.approx(1.0)
    assert len(stats["predictions"]) == 3
    assert stats["predictions"][0]["text"] == "#### 42"
    # prompt longer than max_prompt_tokens is skipped
    stats2 = probe_domain(model, tok, bank, max_prompt_tokens=20, max_new_tokens=4, buckets=["easy_too_long"])
    assert stats2["easy_too_long"]["total"] == 0 and stats2["easy_too_long"]["acc"] == 0.0


def test_build_probe_bank_real_tokenizer_small():
    tok_path = Path(__file__).resolve().parents[1] / "data" / "tokenizer.json"
    if not tok_path.exists():
        pytest.skip("tokenizer.json not trained yet")
    from loopmoe.tokenizer import BPETokenizer

    tok = BPETokenizer.load(tok_path)
    bank = build_probe_bank(tok, domains=["math", "logic"], tasks_per_bucket=4, max_prompt_tokens=140)
    assert set(bank) == {"math", "logic"}
    for d, buckets in bank.items():
        assert set(buckets) == set(DIFFICULTY_BUCKETS)
        for b, tasks in buckets.items():
            assert len(tasks) == 4
            for t in tasks:
                assert t.answer
                assert 0 < len(t.prompt_ids) <= 140
                assert t.domain == d and t.bucket == b
    # deterministic across calls
    bank2 = build_probe_bank(tok, domains=["math", "logic"], tasks_per_bucket=4, max_prompt_tokens=140)
    for d in bank:
        for b in bank[d]:
            assert [t.prompt for t in bank[d][b]] == [t.prompt for t in bank2[d][b]]
            assert [t.answer for t in bank[d][b]] == [t.answer for t in bank2[d][b]]
