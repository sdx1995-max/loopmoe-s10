import math

import pytest
import torch
import torch.nn as nn

from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE
from loopmoe.optim import (
    ModelEMA,
    build_optimizer,
    build_param_groups,
    is_no_decay_param,
    set_optimizer_lr,
    wsd_lr_multiplier,
)


def test_wsd_lr_multiplier_shape():
    total = 100
    m = lambda s: wsd_lr_multiplier(s, total, warmup_frac=0.02, stable_frac=0.80, min_lr_frac=0.10)
    assert m(0) == pytest.approx(0.5)
    assert m(1) == pytest.approx(1.0)
    assert m(2) == pytest.approx(1.0)
    assert m(40) == pytest.approx(1.0)
    assert m(79) == pytest.approx(1.0)
    assert m(80) == pytest.approx(1.0)
    # decreasing through decay to min_lr_frac
    vals = [m(s) for s in range(80, 101)]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))
    assert m(99) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 19 / 20)), rel=1e-6)
    assert m(100) == pytest.approx(0.10)
    assert m(500) == pytest.approx(0.10)
    # degenerate
    assert wsd_lr_multiplier(0, 1) == pytest.approx(1.0)
    assert wsd_lr_multiplier(0, 10, warmup_frac=0.0) == pytest.approx(1.0)


def test_param_groups_and_optimizer_cover_all_params():
    torch.manual_seed(0)
    model = LoopMoE(ModelConfig.tiny_for_tests())
    groups = build_param_groups(model, weight_decay=0.1)
    names = {g["name"]: g for g in groups}
    assert set(names) == {"decay", "no_decay"}
    assert names["decay"]["weight_decay"] == 0.1
    assert names["no_decay"]["weight_decay"] == 0.0
    n_decay = sum(p.numel() for p in names["decay"]["params"])
    n_no_decay = sum(p.numel() for p in names["no_decay"]["params"])
    assert n_decay + n_no_decay == model.num_parameters()
    # norms and loop conditioning parameters never decay
    decay_ids = {id(p) for p in names["decay"]["params"]}
    for name, p in model.named_parameters():
        if "norm" in name or "loop_emb" in name or "input_gates" in name:
            assert id(p) not in decay_ids, name
    assert id(model.token_emb.weight) in decay_ids
    # tied lm_head weight is not duplicated
    assert is_no_decay_param("blocks.0.attn_norm.weight", torch.ones(4))
    assert not is_no_decay_param("token_emb.weight", torch.ones(2, 2))

    opt = build_optimizer(model, lr=1e-2, weight_decay=0.1)
    set_optimizer_lr(opt, 5e-3)
    assert all(g["lr"] == 5e-3 for g in opt.param_groups)
    x = torch.randint(0, 32, (2, 5))
    logits, ce, aux, z = model(x, labels=x, return_logits=True)
    loss = ce + 0.01 * aux + 0.001 * z
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


def test_model_ema_math_apply_and_roundtrip():
    torch.manual_seed(0)
    lin = nn.Linear(3, 2)
    ema = ModelEMA(lin, decay=0.9, warmup_updates=0)
    orig = lin.weight.detach().clone()
    with torch.no_grad():
        lin.weight.add_(1.0)
    new = lin.weight.detach().clone()
    assert ema.update(lin) is True
    expected = 0.9 * orig + 0.1 * new
    assert torch.allclose(ema.shadow["weight"], expected, atol=1e-6)
    # call count / update_every
    ema2 = ModelEMA(lin, decay=0.9, warmup_updates=0, update_every=2)
    assert ema2.update(lin) is False
    assert ema2.update(lin) is True
    assert ema2.num_updates == 1
    # apply_to copies shadow into a target model
    with torch.no_grad():
        lin.weight.zero_()
    ema.apply_to(lin)
    assert torch.allclose(lin.weight, expected, atol=1e-6)

    state = ema.state_dict()
    restored = ModelEMA(lin, decay=0.5, warmup_updates=0)
    restored.load_state_dict(state)
    assert restored.decay == 0.9
    assert restored.num_updates == ema.num_updates
    for k, v in ema.shadow.items():
        assert torch.allclose(restored.shadow[k], v)
    # warmup schedule ramps toward decay
    lin2 = nn.Linear(2, 2)
    ema3 = ModelEMA(lin2, decay=0.999, warmup_updates=10)
    assert ema3._effective_decay() == pytest.approx(1 / 10)
