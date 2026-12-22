"""Tests for warm-start expansion (loopmoe.expand), the new model presets, the v2
data plan, sequence-schedule parsing and pipeline variant tags.  CPU only, tiny
models."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.expand import (  # noqa: E402
    expand_model_state,
    expanded_model_from_state,
)
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.plan import (  # noqa: E402
    PRETRAIN_PLANS,
    iter_plan_streams,
    planned_tokens_by_domain,
)
from loopmoe.trainer import parse_seq_schedule, planned_total_steps  # noqa: E402


def _tiny_cfg(**over) -> ModelConfig:
    base = dict(
        vocab_size=128, d_model=32, n_heads=4, n_layers_per_loop=1, n_loops=2,
        d_ff=32, n_experts=4, top_k=2, n_shared=1, max_seq_len=32,
        grad_checkpoint=False,
    )
    base.update(over)
    return ModelConfig(**base)


def _state(model: LoopMoE) -> dict:
    return {"model": model.state_dict(), "model_config": model.cfg.to_dict()}


def _forward(model: LoopMoE, ids: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        logits, _ce, _aux, _z = model(ids, labels=ids, return_logits=True)
    return logits


def test_presets_and_counts():
    assert ModelConfig.main_run().n_experts == 16
    assert ModelConfig.main_run().d_ff == 512
    e20 = ModelConfig.main_run_e20()
    assert e20.n_experts == 20 and e20.d_ff == 512 and e20.top_k == 3
    wide = ModelConfig.main_run_e20_wide()
    assert wide.n_experts == 20 and wide.d_ff == 1024 and wide.top_k == 3
    with torch.device("meta"):
        m20 = LoopMoE(e20)
        mw = LoopMoE(wide)
    assert m20.num_parameters() == 39_347_712
    assert m20.num_active_parameters() == 12_603_392
    assert mw.num_parameters() == 72_377_856
    assert mw.num_active_parameters() == 18_894_848


def test_widening_only_is_function_preserving():
    torch.manual_seed(0)
    old_cfg = _tiny_cfg(d_ff=32)
    new_cfg = _tiny_cfg(d_ff=64)
    old = LoopMoE(old_cfg).eval()
    new_sd = expand_model_state(_state(old), new_cfg, seed=1)
    new = LoopMoE(new_cfg).eval()
    new.load_state_dict(new_sd)
    ids = torch.randint(0, old_cfg.vocab_size, (2, 12))
    logits_old = _forward(old, ids)
    logits_new = _forward(new, ids)
    assert torch.allclose(logits_old, logits_new, atol=1e-5, rtol=1e-4)
    # new hidden columns of w_down are exactly zero, shared experts included
    for b in range(new_cfg.n_layers_per_loop):
        for name in ("experts.0", "experts.3", "shared.0"):
            wd = new_sd[f"blocks.{b}.moe.{name}.w_down.weight"]
            assert float(wd[:, 32:].abs().max()) == 0.0
            wg = new_sd[f"blocks.{b}.moe.{name}.w_gate.weight"]
            assert wg.shape == (64, 32) and float(wg[32:].abs().max()) > 0.0


def test_expand_width_and_experts():
    torch.manual_seed(0)
    old_cfg = _tiny_cfg(n_experts=4, d_ff=32)
    new_cfg = _tiny_cfg(n_experts=6, d_ff=64)
    old = LoopMoE(old_cfg)
    st = _state(old)
    new_sd = expand_model_state(
        st, new_cfg, donors=[2, 0], expert_noise=0.001, router_noise=0.02, seed=7
    )
    new = LoopMoE(new_cfg)
    new.load_state_dict(new_sd)  # exact key/shape match
    # router: old rows kept, new rows are donor rows + noise
    for b in range(new_cfg.n_layers_per_loop):
        r_old = st["model"][f"blocks.{b}.moe.router.weight"]
        r_new = new_sd[f"blocks.{b}.moe.router.weight"]
        assert r_new.shape == (6, 32)
        assert torch.equal(r_new[:4], r_old)
        assert torch.allclose(r_new[4], r_old[2], atol=0.2)
        assert not torch.equal(r_new[4], r_old[2])
        assert torch.allclose(r_new[5], r_old[0], atol=0.2)
        # cloned expert 4 inherits widened donor 2 (top-left old slices) + small noise
        for p, sl in (("w_gate", "rows"), ("w_up", "rows"), ("w_down", "cols")):
            donor = st["model"][f"blocks.{b}.moe.experts.2.{p}.weight"]
            clone = new_sd[f"blocks.{b}.moe.experts.4.{p}.weight"]
            if sl == "rows":
                assert torch.allclose(clone[:32], donor, atol=0.02)
                assert not torch.equal(clone[:32], donor)
            else:
                assert torch.allclose(clone[:, :32], donor, atol=0.02)
                # new width columns of every expert stay zero
                assert float(clone[:, 32:].abs().max()) == 0.0
    ids = torch.randint(0, old_cfg.vocab_size, (2, 10))
    logits = _forward(new, ids)
    assert torch.isfinite(logits).all()


def test_rejects_invalid_targets():
    old = LoopMoE(_tiny_cfg())
    st = _state(old)
    with pytest.raises(ValueError):
        expand_model_state(st, _tiny_cfg())  # identical config
    with pytest.raises(ValueError):
        expand_model_state(st, _tiny_cfg(n_experts=2))  # shrink
    with pytest.raises(ValueError):
        expand_model_state(st, _tiny_cfg(d_ff=16))  # shrink
    with pytest.raises(ValueError):
        expand_model_state(st, _tiny_cfg(d_ff=64, n_loops=3))  # structural change
    with pytest.raises(ValueError):
        expand_model_state(st, _tiny_cfg(n_experts=6), donors=[])
    # deterministic with the same seed
    a = expand_model_state(st, _tiny_cfg(n_experts=6, d_ff=64), donors=[1, 2], seed=3)
    b = expand_model_state(st, _tiny_cfg(n_experts=6, d_ff=64), donors=[1, 2], seed=3)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_expanded_model_helper():
    old = LoopMoE(_tiny_cfg())
    target = _tiny_cfg(n_experts=6, d_ff=64)
    m = expanded_model_from_state(_state(old), target, donors=[3, 1], seed=11)
    assert isinstance(m, LoopMoE) and m.cfg.n_experts == 6 and m.cfg.d_ff == 64
    assert m.cfg.to_dict() == target.to_dict()


def test_seq_schedule_and_planned_steps():
    assert parse_seq_schedule("1024") == ((0.0, 1024),)
    assert parse_seq_schedule("0.75:1024,0.0:256,0.5:512") == ((0.0, 256), (0.5, 512), (0.75, 1024))
    with pytest.raises(ValueError):
        parse_seq_schedule("0.5:512")
    with pytest.raises(ValueError):
        parse_seq_schedule("")
    # a constant-1024 phase with micro_batch=4 is 8192 tokens/step
    steps = planned_total_steps(500_000_000, micro_batch=4, grad_accum=2, seq_schedule=((0.0, 1024),))
    assert steps == 61_035


def test_plan_v2_streams_and_totals():
    assert set(PRETRAIN_PLANS) == {"v1", "v2"}
    assert sum(planned_tokens_by_domain("v1").values()) == 497_500_000
    v2 = planned_tokens_by_domain("v2")
    assert sum(v2.values()) == 1_519_852_941
    names = [n for n, _ in iter_plan_streams("v2")]
    assert len(names) == len(set(names)) == 38
    for expected in ("metamathqa", "mathinstruct", "magicoder_oss", "krynex_cyber", "krynex_science"):
        assert expected in names
    synth = {n: s["tokens"] for n, s in iter_plan_streams("v2") if s["kind"] == "synth"}
    assert synth["synth_logic_hard"] == 40_000_000
    assert synth["synth_code_easy"] == 20_000_000
    # real shares within each domain sum to 1
    for domain, plan in PRETRAIN_PLANS["v2"].items():
        shares = [s.get("share", 0.0) for s in plan["streams"].values()]
        assert abs(sum(shares) - 1.0) < 1e-9, domain


def test_sources_include_new_downloads():
    from loopmoe.sources import SOURCES

    for key in ("metamathqa", "mathinstruct", "magicoder-oss"):
        assert key in SOURCES


def test_pipeline_variant_tags():
    import run_pipeline as rp

    v1 = dict(rp._stages())
    assert "--label" in v1["eval_sft"] and "sft" in v1["eval_sft"]
    assert not any("_e20" in part for part in v1["eval_sft"])

    tagged = rp._stages("e20")
    by = dict(tagged)
    assert [n for n, _ in tagged] == [n for n, _ in rp._stages()]
    joined = " ".join(by["eval_star_r2"])
    assert "star_r2_e20" in joined and "eval_star_r2_e20.json" in joined
    assert "pretrain_e20" in " ".join(by["eval_pretrain"])
    assert "sft_e20" in " ".join(by["train_sft"]) and "reports_e20" in " ".join(by["train_sft"])
    assert "star_r1_e20.jsonl" in " ".join(by["star_r1"])
    assert "star_r2_e20.jsonl" in " ".join(by["star_r2"])
    assert "star_r2_sc_e20" in " ".join(by["eval_star_r2_sc"])
    soup = " ".join(by["soup"])
    assert "soup_e20" in soup and "eval_soup_e20.json" in soup
    dash = " ".join(by["dashboard"])
    assert "reports_e20" in dash and "soup_e20" in dash
    assert rp.reports_dir_for("e20").name == "reports_e20"
    assert rp.reports_dir_for("").name == "reports"

def test_heterogeneous_moe_forward_and_width_aware_aux():
    from loopmoe.expand import grow_one_expert  # noqa: F401

    cfg = _tiny_cfg(n_experts=4, top_k=2, d_ff=32)
    raw = cfg.to_dict()
    raw["expert_d_ff"] = (32, 48, 32, 64)
    raw["shared_d_ff"] = 40
    raw["width_aware_aux"] = True
    hcfg = ModelConfig.from_dict(raw)
    torch.manual_seed(0)
    m = LoopMoE(hcfg)
    assert [e.w_gate.out_features for e in m.blocks[0].moe.experts] == [32, 48, 32, 64]
    assert m.blocks[0].moe.shared[0].w_gate.out_features == 40
    ids = torch.randint(0, hcfg.vocab_size, (2, 8))
    logits, ce, aux, z = m(ids, labels=ids, return_logits=True)
    assert logits.shape == (2, 8, hcfg.vocab_size) and torch.isfinite(logits).all()
    assert torch.isfinite(ce) and torch.isfinite(aux) and torch.isfinite(z)
    ce.backward()
    assert m.blocks[0].moe.router.weight.grad is not None
    assert any(e.w_gate.weight.grad is not None for e in m.blocks[0].moe.experts)
    cfg2 = ModelConfig.from_dict(hcfg.to_dict())
    assert cfg2.expert_d_ff == (32, 48, 32, 64) and cfg2.shared_d_ff == 40 and cfg2.width_aware_aux
    base = ModelConfig.main_run_e10_base()
    assert base.n_experts == 10 and base.top_k == 2
    assert base.routed_widths() == (2048,) * 10 and base.shared_width() == 1024


def test_merge_experts_exact_sum_and_router_mean():
    from loopmoe.expand import merge_experts_state

    torch.manual_seed(0)
    old_cfg = _tiny_cfg(n_experts=4, top_k=2, d_ff=32)
    old = LoopMoE(old_cfg)
    raw = old_cfg.to_dict()
    raw.update(n_experts=2, top_k=1, d_ff=64, expert_d_ff=(64, 64), shared_d_ff=32, width_aware_aux=True)
    new_cfg = ModelConfig.from_dict(raw)
    pairs = [(0, 1), (2, 3)]
    new_sd = merge_experts_state(_state(old), new_cfg, pairs)
    new = LoopMoE(new_cfg)
    new.load_state_dict(new_sd)
    xs = torch.randn(5, old_cfg.d_model)
    with torch.no_grad():
        for e, (a, b) in enumerate(pairs):
            y_new = new.blocks[0].moe.experts[e](xs)
            y_sum = old.blocks[0].moe.experts[a](xs) + old.blocks[0].moe.experts[b](xs)
            assert torch.allclose(y_new, y_sum, atol=1e-5)
        ro = old.blocks[0].moe.router.weight
        rn = new.blocks[0].moe.router.weight
        for e, (a, b) in enumerate(pairs):
            assert torch.allclose(rn[e], 0.5 * (ro[a] + ro[b]), atol=1e-6)
    ids = torch.randint(0, old_cfg.vocab_size, (2, 8))
    logits = _forward(new, ids)
    assert torch.isfinite(logits).all()


def test_grow_one_expert_parity_and_hetero_expand():
    from loopmoe.expand import expand_model_state, grow_one_expert

    torch.manual_seed(1)
    cfg0 = _tiny_cfg(n_experts=4, top_k=2, d_ff=32)
    raw = cfg0.to_dict()
    raw.update(expert_d_ff=(32, 32, 32, 32), shared_d_ff=32)
    cfg0 = ModelConfig.from_dict(raw)
    m0 = LoopMoE(cfg0)
    st = _state(m0)
    cfg1, sd1 = grow_one_expert(st, 2, 16, seed=3)
    assert cfg1.expert_d_ff == (32, 32, 48, 32)
    m1 = LoopMoE(cfg1)
    m1.load_state_dict(sd1)
    ids = torch.randint(0, cfg0.vocab_size, (2, 10))
    l0 = _forward(m0, ids)
    l1 = _forward(m1, ids)
    assert torch.allclose(l0, l1, atol=1e-5)
    raw2 = cfg1.to_dict()
    raw2["expert_d_ff"] = (48, 48, 48, 32)
    cfg2 = ModelConfig.from_dict(raw2)
    sd2 = expand_model_state({"model_config": cfg1.to_dict(), "model": sd1}, cfg2, seed=5)
    m2 = LoopMoE(cfg2)
    m2.load_state_dict(sd2)
    assert torch.allclose(l1, _forward(m2, ids), atol=1e-5)
