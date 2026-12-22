import json
import math
from pathlib import Path

import pytest
import torch

from loopmoe import eval as ev
from loopmoe import star
from loopmoe.checkpoint import load_model
from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE
from loopmoe.tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK_PATH = ROOT / "data" / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    if not TOK_PATH.exists():
        pytest.skip("trained tokenizer not available")
    return BPETokenizer.load(TOK_PATH)


@pytest.fixture(scope="module")
def tiny_vocab():
    return ModelConfig(
        vocab_size=8192, d_model=32, n_heads=4, n_layers_per_loop=1, n_loops=2,
        d_ff=32, n_experts=4, top_k=2, n_shared=1, max_seq_len=256,
        grad_checkpoint=False,
    )


def _tiny_model(cfg, seed=0):
    torch.manual_seed(seed)
    return LoopMoE(cfg)


def _save_ckpt(path, model, kind="test", step=1, ema=None):
    state = {
        "version": 1, "kind": kind, "step": step, "tokens_seen": step * 100,
        "model_config": model.cfg.to_dict(), "model": model.state_dict(),
        "ema": ema,
    }
    torch.save(state, path)
    return path


def test_numeric_match_and_load_gsm8k():
    assert ev.numeric_match("1,200", "1200")
    assert ev.numeric_match("42.0", "42")
    assert not ev.numeric_match("42", "43")
    pairs = ev.load_gsm8k_test(ROOT / "downloads" / "gsm8k" / "test.parquet", limit=3)
    assert len(pairs) == 3
    for q, a in pairs:
        assert isinstance(q, str) and q.strip()
        assert a and "####" not in a
        float(a.replace(",", ""))


def test_generate_texts_and_truncation(tokenizer, tiny_vocab):
    model = _tiny_model(tiny_vocab, seed=1)
    model.eval()
    prompts = ["### Instruction:\nAdd 1 and 2.\n\n### Response:\n", "Hello", "abc def ghi"]
    out = ev.generate_texts(model, tokenizer, prompts, max_new_tokens=5, batch_size=2, temperature=0.0)
    assert len(out) == 3
    for r in out:
        assert set(r) >= {"prompt_ids", "text", "ids", "truncated"}
        assert len(r["ids"]) <= 5
        assert isinstance(r["text"], str)
    out2 = ev.generate_texts(model, tokenizer, prompts, max_new_tokens=5, batch_size=2, temperature=0.0)
    assert [r["ids"] for r in out] == [r["ids"] for r in out2]  # greedy deterministic
    # prompt limit drops too-long prompts
    out3 = ev.generate_texts(model, tokenizer, prompts, max_new_tokens=5, batch_size=2, max_prompt_tokens=2)
    assert out3[0]["truncated"] is True and out3[0]["ids"] == []
    # sampling is seeded (identical batch sizes reproduce identical draws)
    s1 = ev.generate_texts(model, tokenizer, prompts, max_new_tokens=6, batch_size=3, temperature=0.9, seed=7)
    s2 = ev.generate_texts(model, tokenizer, prompts, max_new_tokens=6, batch_size=3, temperature=0.9, seed=7)
    assert [r["ids"] for r in s1] == [r["ids"] for r in s2]


def test_eval_bank_synthetic_and_loop_ablation(tokenizer, tiny_vocab, tmp_path):
    model = _tiny_model(tiny_vocab, seed=2)
    bank = ev.build_eval_bank(tokenizer, domains=["math"], tasks_per_bucket=3, seed=12345,
                              max_prompt_tokens=120)
    assert set(bank["math"].keys()) == {"easy", "medium", "hard"}
    assert all(len(v) == 3 for v in bank["math"].values())
    res = ev.eval_synthetic(model, tokenizer, bank, max_new_tokens=8, batch_size=4,
                            return_predictions=True)
    assert res["overall"]["total"] == 9
    assert 0.0 <= res["overall"]["acc"] <= 1.0
    assert len(res["predictions"]) == 9
    summ = ev.summarize_synthetic(res)
    assert summ["domains"]["math"]["by_category"]
    assert all(isinstance(v, float) for v in summ["domains"]["math"]["by_category"].values())
    assert summ["domains"]["math"]["easy"] == res["domains"]["math"]["easy"]

    abl = ev.eval_loop_ablation(model, tokenizer, bank, max_new_tokens=4, batch_size=4)
    assert set(abl["loops"].keys()) == {"1", "2"}
    assert abl["original_n_loops"] == 2
    assert model.cfg.n_loops == 2

    # evaluate_checkpoint end-to-end
    ck = _save_ckpt(tmp_path / "ck.pt", model, step=7,
                    ema={"shadow": {k: v.clone() for k, v in model.state_dict().items()}})
    rep = ev.evaluate_checkpoint(ck, tokenizer, device="cpu", use_ema=True, tasks_per_bucket=2,
                                 max_new_tokens=4, batch_size=4, seed=999, max_prompt_tokens=120)
    assert rep["kind"] == "test" and rep["step"] == 7 and rep["use_ema"] is True
    assert rep["synthetic"]["overall"]["total"] == 30  # 5 domains x 3 buckets x 2 tasks
    assert set(rep["samples"].keys()) == {"english", "code", "math", "logic", "instruct"}


def test_soup_averages_weights(tokenizer, tiny_vocab, tmp_path):
    m1 = _tiny_model(tiny_vocab, seed=3)
    m2 = _tiny_model(tiny_vocab, seed=4)
    s1 = {k: v.clone() for k, v in m1.state_dict().items()}
    e1 = {"shadow": {k: (v * 2).clone() for k, v in s1.items()}}
    p1 = _save_ckpt(tmp_path / "a.pt", m1, step=1, ema=e1)
    p2 = _save_ckpt(tmp_path / "b.pt", m2, step=2, ema=None)

    soup_path = tmp_path / "soup.pt"
    soup = ev.make_soup([p1, p2], weights=[1, 3], use_ema=True, out_path=soup_path)
    assert soup["kind"] == "soup" and soup["soup"]["sources"] == 2
    model, st = load_model(soup_path, device="cpu")
    sd1, sd2 = s1, m2.state_dict()
    for k, v in model.state_dict().items():
        # weights 1:3; checkpoint A's EMA shadow is 2*A
        expected = (0.25 * (2 * sd1[k].float()) + 0.75 * sd2[k].float()).to(v.dtype)
        assert torch.allclose(v.float(), expected.float(), atol=1e-5), k

    # raw soup ignores EMA
    soup2 = ev.make_soup([p1, p2], weights=[1, 1], use_ema=False)
    for k, v in soup2["model"].items():
        expected = (s1[k].float() + sd2[k].float()) / 2
        assert torch.allclose(v.float(), expected.to(v.dtype).float(), atol=1e-5), k

    # mismatched EMA shadow keys raise
    p3 = _save_ckpt(tmp_path / "c.pt", m1, ema={"shadow": {"bogus": torch.zeros(1)}})
    with pytest.raises(ValueError):
        ev.soup_state_dicts([torch.load(p1, weights_only=False), torch.load(p3, weights_only=False)])


def test_soup_ema_shadow_missing_tied_alias(tiny_vocab):
    # Real EMA shadows come from named_parameters(): with tied embeddings the
    # shadow has no "lm_head.weight" key. Soup must resolve the alias.
    m1 = _tiny_model(tiny_vocab, seed=11)
    m2 = _tiny_model(tiny_vocab, seed=12)
    assert m1.cfg.tie_embeddings
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert "lm_head.weight" in sd1 and "token_emb.weight" in sd1
    ema1 = {"shadow": {n: (p.detach() * 2.0).clone() for n, p in m1.named_parameters()}}
    ema2 = {"shadow": {n: (p.detach() * 2.0).clone() for n, p in m2.named_parameters()}}
    assert "lm_head.weight" not in ema1["shadow"] and "token_emb.weight" in ema1["shadow"]
    s1 = {"model_config": m1.cfg.to_dict(), "model": sd1, "ema": ema1, "step": 1, "tokens_seen": 10}
    s2 = {"model_config": m2.cfg.to_dict(), "model": sd2, "ema": ema2, "step": 2, "tokens_seen": 20}
    soup = ev.soup_state_dicts([s1, s2], weights=[1, 3], use_ema=True)
    assert set(soup["model"].keys()) == set(sd1.keys())
    # EMA shadow was 2*raw; weights 1:3
    exp_emb = (0.25 * 2 * sd1["token_emb.weight"].float() + 0.75 * 2 * sd2["token_emb.weight"].float())
    assert torch.allclose(soup["model"]["token_emb.weight"].float(), exp_emb, atol=1e-5)
    assert torch.allclose(soup["model"]["lm_head.weight"].float(), exp_emb, atol=1e-5)
    # loading the soup into LoopMoE keeps the tied embedding
    m, st = _model_from_soup(soup, tiny_vocab)
    assert m.lm_head.weight is m.token_emb.weight
    # a mixed soup (EMA state without the alias + raw state with it) still
    # averages every key with the right weights
    s3 = {"model_config": m2.cfg.to_dict(), "model": sd2, "ema": None, "step": 3, "tokens_seen": 30}
    mixed = ev.soup_state_dicts([s1, s3], weights=[1, 1], use_ema=True)
    exp_mixed = (0.5 * 2 * sd1["token_emb.weight"].float() + 0.5 * sd2["token_emb.weight"].float())
    assert torch.allclose(mixed["model"]["token_emb.weight"].float(), exp_mixed, atol=1e-5)
    assert torch.allclose(mixed["model"]["lm_head.weight"].float(), exp_mixed, atol=1e-5)


def _model_from_soup(soup, cfg):
    from loopmoe.checkpoint import model_from_state

    return model_from_state(soup, device="cpu", use_ema=False)


def test_star_bank_rejection_and_merge(tokenizer, tiny_vocab, tmp_path):
    prompts = star.build_star_prompts(
        tokenizer, {"math": 8, "logic": 4, "code": 4, "story": 4, "instruct": 4},
        gsm8k_count=2, max_prompt_tokens=200, seed=77,
    )
    assert len(prompts) >= 24
    cats = {p["category"] for p in prompts}
    assert "gsm8k" in cats and "code_output" in cats
    assert all(p["prompt"].startswith("### Instruction:") for p in prompts)
    assert all(p["gold"] for p in prompts)

    model = _tiny_model(tiny_vocab, seed=5)
    cfg = star.RejectionConfig(samples=2, temperature=0.9, top_p=0.95, max_new_tokens=4,
                               batch_size=4, hint_frac=1.0, seed=1)
    accepted, stats = star.rejection_sample(model, tokenizer, prompts[:10], cfg)
    assert stats["prompts"] == 10 and stats["samples_per_prompt"] == 2
    n_star = sum(1 for e in accepted if e["source"] == "star")
    n_hint = sum(1 for e in accepted if e["source"] == "star_hint")
    assert stats["accepted"] == n_star
    assert stats["hint_prompts"] == n_hint == stats["no_correct_prompts"]
    assert len(accepted) == n_star + n_hint
    assert set(stats["by_domain"].keys()) <= {"math", "logic", "code", "story", "instruct"}
    for e in accepted:
        assert set(e) == {"instruction", "prompt_kind", "context", "response", "category", "domain", "source"}

    base = tmp_path / "base.jsonl"
    base_rows = [
        {"instruction": f"q{i}", "prompt_kind": "plain", "context": "", "response": "a",
         "category": "math_add" if i % 2 else "gsm8k", "domain": "math", "source": "synth"}
        for i in range(20)
    ]
    base.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    out = tmp_path / "merged.jsonl"
    info = star.merge_star_with_replay(accepted, base, out, replay_frac=0.5, star_repeat=2, seed=3)
    merged = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(merged) == info["total"] == len(accepted) * 2 + 10
    assert info["replay"] == 10 and info["star"] == len(accepted) * 2
    assert sum(1 for r in merged if r["source"] == "synth") == 10


def test_star_category_prompts(tokenizer):
    prompts = star.build_star_category_prompts(
        tokenizer, {"logic_truth": 5, "logic_knights": 3, "code_output": 4},
        max_prompt_tokens=400, seed=123,
    )
    from collections import Counter

    c = Counter(p["category"] for p in prompts)
    assert c == {"logic_truth": 5, "logic_knights": 3, "code_output": 4}
    for p in prompts:
        assert p["prompt"].startswith("### Instruction:")
        assert p["gold"] and p["gold_response"]
        assert p["domain"] == p["category"].split("_", 1)[0]
    assert len({p["prompt"] for p in prompts}) == len(prompts)
    with pytest.raises(ValueError):
        star.build_star_category_prompts(tokenizer, {"not_a_category": 2}, seed=1)


def test_eval_gsm8k_greedy_and_self_consistency(tokenizer, tiny_vocab):
    model = _tiny_model(tiny_vocab, seed=6)
    examples = [
        ("What is 2 + 2?", "4"),
        ("What is 3 + 3?", "6"),
    ]
    g = ev.eval_gsm8k(model, tokenizer, examples, max_new_tokens=4, batch_size=2, sampling=False)
    assert g["mode"] == "greedy" and g["examples"] == 2 and len(g["records"]) == 2
    assert 0.0 <= g["acc"] <= 1.0
    # self-consistency: determinism when temperature is tiny and votes counted
    sc = ev.eval_gsm8k(model, tokenizer, examples[:1], max_new_tokens=4, batch_size=2,
                       sampling=True, temperature=0.01, top_p=0.9, samples_per_problem=3, seed=11)
    assert sc["mode"] == "self_consistency" and sc["k"] == 3
    assert len(sc["records"][0]["preds"]) == 3
    assert sc["first_correct"] == int(sc["records"][0]["first_correct"])
    assert 0 <= sc["vote_correct"] <= 1
