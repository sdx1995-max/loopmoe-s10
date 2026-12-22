"""Tests for YaRN RoPE scaling, attention temperature scaling and selective tuning."""
import math

import pytest
import torch

from loopmoe.config import ModelConfig
from loopmoe.model import Attention, LoopMoE, build_rope_cache


def test_rope_cache_neutral_shape_bounds():
    cos, sin = build_rope_cache(64, 16, 10000.0)
    assert cos.shape == (64, 8) and sin.shape == (64, 8)
    assert float(cos.abs().max()) <= 1.0 and float(sin.abs().max()) <= 1.0
    # first position is angle 0
    assert torch.allclose(cos[0], torch.ones(8)) and torch.allclose(sin[0], torch.zeros(8))


def test_rope_cache_yarn_factor_and_mscale():
    base_c, base_s = build_rope_cache(256, 64, 10000.0)
    y_c, y_s = build_rope_cache(256, 64, 10000.0, yarn_factor=8.0, yarn_orig_len=1024)
    mscale = 0.1 * math.log(8.0) + 1.0
    assert float(y_c.abs().max()) > 1.05  # mscale > 1 amplifies
    # slow-rotating (high index) dims are unchanged apart from the mscale factor
    ratio = (y_c[7, -1] / base_c[7, -1]).item()
    assert abs(ratio - mscale) < 1e-4
    # fast-rotating (index 0) dims are interpolated by 1/factor
    expected = math.cos(7 * (1.0 / 8.0)) * mscale
    assert abs(float(y_c[7, 0]) - expected) < 1e-4
    # explicit mscale override
    z_c, _ = build_rope_cache(32, 64, 10000.0, yarn_factor=4.0, yarn_mscale=2.5)
    assert abs(float(z_c.abs().max()) - 2.5) < 0.05


def test_attention_temperature_scaling():
    cfg = ModelConfig.tiny_for_tests()
    cfg.attn_temp_scale = 0.8
    cfg.attn_temp_dynamic = 0.1
    cfg.rope_yarn_orig_len = 16
    attn = Attention(cfg)
    assert abs(attn._eff_scale(16) - attn.scale * 0.8) < 1e-9
    assert attn._eff_scale(64) > attn._eff_scale(16)
    attn2 = Attention(cfg)
    attn2.attn_temp_dynamic = 0.0
    assert abs(attn2._eff_scale(128) - attn2.scale * 0.8) < 1e-9


def test_model_forward_with_yarn_long_context():
    cfg = ModelConfig.tiny_for_tests()
    cfg.max_seq_len = 96
    cfg.rope_yarn_factor = 6.0
    cfg.rope_yarn_orig_len = 16
    cfg.attn_temp_dynamic = 0.1
    cfg.attn_temp_scale = 0.9
    model = LoopMoE(cfg)
    assert tuple(model.rope_cos.shape) == (96, cfg.d_model // cfg.n_heads // 2)
    ids = torch.randint(0, cfg.vocab_size, (1, 96))
    logits, ce, aux, z = model(ids, return_logits=True)
    assert logits.shape == (1, 96, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    logits.sum().backward()


def test_selective_parameter_groups_freeze_experts():
    from loopmoe.longctx import selective_parameter_groups
    cfg = ModelConfig.tiny_for_tests()
    model = LoopMoE(cfg)
    params, summary = selective_parameter_groups(model)
    assert summary["trainable_tensors"] == cfg.n_layers_per_loop * 3  # qkv, o_proj, router per block
    assert 0 < summary["trainable_params"] < summary["total_params"] // 2
    for name, p in model.named_parameters():
        if ".experts." in name or ".shared." in name or "token_emb" in name or "lm_head" in name:
            assert not p.requires_grad, name
    # attention + router must be trainable
    for name, p in model.named_parameters():
        if name.endswith(".attn.qkv.weight") or name.endswith(".moe.router.weight"):
            assert p.requires_grad, name


def test_eval_long_tiny_cpu():
    from loopmoe.longctx import eval_long
    cfg = ModelConfig.tiny_for_tests()
    cfg.max_seq_len = 64
    model = LoopMoE(cfg)
    model.eval()
    docs = [[5] * 64, list(range(1, 41))]
    res = eval_long(model, docs, max_seq=64, device="cpu")
    assert res["tokens"] == 63 + 39
    assert res["nll"] > 0 and "0-512" in res["buckets"]


def test_ntk_scaling_only_beyond_orig_len():
    cfg = ModelConfig.tiny_for_tests()
    cfg.max_seq_len = 96
    cfg.rope_yarn_orig_len = 16
    cfg.rope_dynamic_ntk = 4.0
    cfg.attn_temp_dynamic = 0.1
    model = LoopMoE(cfg)
    # <= orig_len: identical to the base buffers
    pos = torch.arange(16)
    c, s = model._rope_cos_sin(pos, 16)
    assert torch.allclose(c, model.rope_cos[:16]) and torch.allclose(s, model.rope_sin[:16])
    # > orig_len: differs (dynamic NTK base scaling)
    c2, s2 = model._rope_cos_sin(torch.arange(16), 64)
    assert not torch.allclose(c2, model.rope_cos[:16])
    # static NTK factor variant also changes only beyond orig_len
    cfg2 = ModelConfig.tiny_for_tests()
    cfg2.max_seq_len = 96
    cfg2.rope_yarn_orig_len = 16
    cfg2.rope_ntk_factor = 8.0
    m2 = LoopMoE(cfg2)
    c3, _ = m2._rope_cos_sin(torch.arange(16), 80)
    assert not torch.allclose(c3, m2.rope_cos[:16])
    # attention scale grows only for total length > orig (dynamic temperature)
    import math
    a = model.blocks[0].attn
    assert abs(a._eff_scale(16) - a.scale) < 1e-9
    assert abs(a._eff_scale(64) - a.scale * (1 + 0.1 * math.log(64 / 16))) < 1e-9


def test_cache_generation_with_dynamic_ntk():
    cfg = ModelConfig.tiny_for_tests()
    cfg.max_seq_len = 96
    cfg.rope_yarn_orig_len = 16
    cfg.rope_dynamic_ntk = 4.0
    cfg.attn_temp_dynamic = 0.1
    model = LoopMoE(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    out = model.generate(ids, max_new_tokens=40, temperature=0.0, eos_id=None)
    assert out.shape == (1, 52)


def test_long_adapter_only_active_beyond_orig_len():
    base_cfg = ModelConfig.tiny_for_tests()
    base_cfg.max_seq_len = 96
    base_cfg.rope_yarn_orig_len = 16
    m0 = LoopMoE(base_cfg)
    m0.eval()
    ad_cfg = ModelConfig.tiny_for_tests()
    ad_cfg.max_seq_len = 96
    ad_cfg.rope_yarn_orig_len = 16
    ad_cfg.long_adapter_rank = 8
    m1 = LoopMoE(ad_cfg)
    m1.load_state_dict(m0.state_dict(), strict=False)
    with torch.no_grad():
        # B=0 at init -> identical outputs at any length
        for T in (16, 48):
            ids = torch.randint(0, base_cfg.vocab_size, (1, T))
            a = m0(ids, return_logits=True)[0]
            b = m1(ids, return_logits=True)[0]
            assert torch.allclose(a, b, atol=1e-6)
        # make the adapter non-zero: short sequences stay identical, long differ
        for blk in m1.blocks:
            with torch.no_grad():
                blk.attn.la_qkv_b.normal_(0, 0.05)
                blk.attn.la_o_b.normal_(0, 0.05)
        ids_short = torch.randint(0, base_cfg.vocab_size, (1, 16))
        ids_long = torch.randint(0, base_cfg.vocab_size, (1, 48))
        assert torch.allclose(m0(ids_short, return_logits=True)[0], m1(ids_short, return_logits=True)[0], atol=1e-6)
        assert not torch.allclose(m0(ids_long, return_logits=True)[0], m1(ids_long, return_logits=True)[0], atol=1e-4)
    # gradients reach adapter params only for long inputs
    m1.train()
    m1.zero_grad()
    m1(ids_short, labels=ids_short)[1].backward()
    assert m1.blocks[0].attn.la_qkv_b.grad is None or float(m1.blocks[0].attn.la_qkv_b.grad.abs().sum()) == 0.0
    m1.zero_grad()
    m1(ids_long, labels=ids_long)[1].backward()
    assert m1.blocks[0].attn.la_qkv_b.grad is not None and float(m1.blocks[0].attn.la_qkv_b.grad.abs().sum()) > 0


def test_config_serialization_roundtrip():
    cfg = ModelConfig.tiny_for_tests()
    cfg.max_seq_len = 8192
    cfg.rope_yarn_factor = 8.0
    cfg.attn_temp_scale = 0.95
    cfg.attn_temp_dynamic = 0.05
    d = cfg.to_dict()
    cfg2 = ModelConfig.from_dict(d)
    assert cfg2.max_seq_len == 8192 and cfg2.rope_yarn_factor == 8.0
    assert cfg2.attn_temp_scale == 0.95 and cfg2.attn_temp_dynamic == 0.05
    # old checkpoints without the new fields still load with neutral defaults
    old = {k: v for k, v in d.items() if not k.startswith(("rope_yarn", "attn_temp"))}
    cfg3 = ModelConfig.from_dict(old)
    assert cfg3.rope_yarn_factor == 1.0 and cfg3.attn_temp_scale == 1.0
