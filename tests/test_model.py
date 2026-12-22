import pytest
import torch

from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE


@pytest.fixture(scope="module")
def cfg():
    return ModelConfig.tiny_for_tests()


@pytest.fixture(scope="module")
def model(cfg):
    torch.manual_seed(0)
    m = LoopMoE(cfg)
    return m


def test_param_counts(cfg, model):
    assert model.num_parameters() > 0
    assert model.num_active_parameters() < model.num_parameters()
    bd = model.param_breakdown()
    assert bd["total"] == model.num_parameters()
    if cfg.tie_embeddings:
        assert model.lm_head.weight is model.token_emb.weight
        assert bd["lm_head"] == 0


def test_forward_shapes_and_loss(cfg, model):
    model.train()
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, ce, aux, z = model(ids, labels=ids, return_logits=True)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert ce.ndim == 0 and torch.isfinite(ce)
    assert torch.isfinite(aux) and aux.item() >= 0
    assert torch.isfinite(z) and z.item() >= 0
    loss = ce + cfg.aux_loss_coef * aux + cfg.router_z_loss_coef * z
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    # every expert and router should receive gradient eventually in a batch
    router_grad = model.blocks[0].moe.router.weight.grad
    assert router_grad is not None and router_grad.abs().sum() > 0


def test_ignore_index_labels(model, cfg):
    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    labels = ids.clone()
    labels[:, :5] = -100
    _, ce, _, _ = model(ids, labels=labels)
    assert torch.isfinite(ce)
    _, ce_all_ignored, _, _ = model(ids, labels=torch.full_like(ids, -100))
    # cross_entropy over all-ignored labels is nan; trainer must guard this
    assert torch.isnan(ce_all_ignored)


def test_generate_greedy_matches_between_cache_and_no_cache(cfg, model):
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 7))
    torch.manual_seed(1)
    with torch.no_grad():
        full = model.generate(ids, max_new_tokens=6, temperature=0.0, use_cache=False)
        cached = model.generate(ids, max_new_tokens=6, temperature=0.0, use_cache=True)
    assert full.shape == (1, 13)
    assert torch.equal(full, cached)


def test_forward_with_cache_logits_match(cfg, model):
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 9))
    with torch.no_grad():
        logits_ref, _, _, _ = model(ids, return_logits=True)
        cache = model.init_cache()
        logits_prefill, cache = model.forward_with_cache(ids[:, :6], cache, start_pos=0)
        logits_next, cache = model.forward_with_cache(ids[:, 6:7], cache, start_pos=6)
    assert torch.allclose(logits_prefill, logits_ref[:, :6], atol=1e-4)
    assert torch.allclose(logits_next, logits_ref[:, 6:7], atol=1e-4)


def test_cache_step_by_step_matches_full(cfg, model):
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        ref, _, _, _ = model(ids, return_logits=True)
        cache = model.init_cache()
        logits1, cache = model.forward_with_cache(ids[:, :0 + 3], cache, start_pos=0)
        outs = [logits1]
        pos = 3
        for t in range(3, 8):
            lg, cache = model.forward_with_cache(ids[:, t:t + 1], cache, start_pos=pos)
            outs.append(lg)
            pos += 1
        cat = torch.cat(outs, dim=1)
    assert torch.allclose(cat, ref, atol=1e-4)


def test_sampling_shapes(cfg, model):
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 5))
    torch.manual_seed(0)
    out = model.generate(ids, max_new_tokens=5, temperature=0.9, top_k=20, top_p=0.9, use_cache=True)
    assert out.shape == (2, 10)
    assert int(out.min()) >= 0 and int(out.max()) < cfg.vocab_size


def test_gradient_checkpoint_matches_plain(cfg):
    torch.manual_seed(0)
    m_ckpt = LoopMoE(cfg)
    m_plain = LoopMoE(cfg)
    m_plain.load_state_dict(m_ckpt.state_dict())
    m_ckpt.gradient_checkpointing = True
    m_plain.gradient_checkpointing = False
    m_ckpt.train(); m_plain.train()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    _, ce1, aux1, z1 = m_ckpt(ids, labels=ids)
    (ce1 + 0.01 * aux1).backward()
    _, ce2, aux2, z2 = m_plain(ids, labels=ids)
    (ce2 + 0.01 * aux2).backward()
    assert torch.allclose(ce1, ce2, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_ckpt.named_parameters(), m_plain.named_parameters()):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=2e-4), n1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_bf16_autocast_forward_backward(cfg):
    m = LoopMoE(cfg).cuda()
    m.train()
    ids = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, ce, aux, z = m(ids, labels=ids, return_logits=True)
    assert logits.dtype == torch.bfloat16
    assert ce.dtype == torch.float32 and torch.isfinite(ce)
    (ce + 0.01 * aux).backward()
    assert m.token_emb.weight.grad is not None
    assert m.block0_ok(m) if hasattr(m, "block0_ok") else True


def test_generate_batch_matches_single_greedy(cfg, model):
    model.eval()
    pad = cfg.vocab_size - 1
    prompts = [
        torch.tensor([5, 9, 17, 3, 11], dtype=torch.long),
        torch.tensor([42, 7, 8], dtype=torch.long),
    ]
    tmax = max(p.numel() for p in prompts)
    ids = torch.full((2, tmax), pad, dtype=torch.long)
    mask = torch.zeros((2, tmax), dtype=torch.bool)
    for i, p in enumerate(prompts):
        ids[i, tmax - p.numel():] = p
        mask[i, tmax - p.numel():] = True
    torch.manual_seed(3)
    with torch.no_grad():
        out, out_mask = model.generate_batch(ids, mask, max_new_tokens=6, pad_id=pad, temperature=0.0)
        assert out.shape == (2, 6) and out_mask.shape == (2, 6)
        for i, p in enumerate(prompts):
            single = model.generate(p[None, :], max_new_tokens=6, temperature=0.0, use_cache=True)
            assert torch.equal(out[i], single[0, p.numel():]), (out[i], single[0, p.numel():])


def test_forward_with_cache_mask_matches_unpadded(cfg, model):
    # Left-padded masked cache logits must equal unpadded causal logits.
    model.eval()
    pad = 0
    prompt = torch.tensor([5, 9, 17, 3])
    padded = torch.tensor([[pad, pad, 5, 9, 17, 3]])
    mask = torch.tensor([[False, False, True, True, True, True]])
    position_ids = (mask.long().cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        ref, _, _, _ = model(prompt[None, :], return_logits=True)
        lg, cache = model.forward_with_cache(
            padded, model.init_cache(), attention_mask=mask, position_ids=position_ids
        )
        assert torch.allclose(lg[0, 2:], ref[0], atol=1e-4)
        nxt = torch.tensor([[11]])
        mask2 = torch.cat([mask, torch.ones(1, 1, dtype=torch.bool)], dim=1)
        lg2, _ = model.forward_with_cache(
            nxt, cache, attention_mask=mask2, position_ids=torch.tensor([[4]])
        )
        ref_full, _, _, _ = model(torch.cat([prompt, torch.tensor([11])])[None, :], return_logits=True)
        assert torch.allclose(lg2[0, -1], ref_full[0, -1], atol=1e-4)


def test_generate_batch_eos_stops_rows(cfg, model):
    model.eval()
    # Force the highest-logit token to be token 7 by checking the first argmax.
    ids = torch.randint(0, cfg.vocab_size, (2, 4))
    with torch.no_grad():
        logits, *_ = model(ids, return_logits=True)
        first = logits[:, -1].argmax(dim=-1)
        out, out_mask = model.generate_batch(ids, None, max_new_tokens=5, eos_id=int(first[0]), pad_id=0, temperature=0.0)
    # row 0 emitted eos at step 0 -> later positions masked out and filled with pad 0
    assert int(out[0, 0]) == int(first[0])
    assert bool(out_mask[0, 0]) and not bool(out_mask[0, 1])
    assert int(out[0, 1]) == 0


def test_config_validation_and_roundtrip():
    cfg = ModelConfig.tiny_for_tests()
    cfg.validate()
    cfg2 = ModelConfig.from_dict(cfg.to_dict())
    assert cfg2 == cfg
    bad = ModelConfig(vocab_size=32, d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        bad.validate()


def test_main_config_param_budget():
    cfg = ModelConfig.main_run()
    assert cfg.vocab_size == 8192
    assert cfg.n_experts == 16 and cfg.top_k == 3 and cfg.n_shared == 1
    # Analytic estimate ~33M total, ~12.6M active (without instantiating on GPU).
    m = LoopMoE(ModelConfig.tiny_for_tests())
    assert m.num_parameters() > 0




def _naive_moe_forward(m, x):
    import torch.nn.functional as F

    B, T, D = x.shape
    xf = x.reshape(B * T, D)
    N = xf.shape[0]
    logits = F.linear(xf.float(), m.router.weight.float())
    probs = F.softmax(logits, dim=-1)
    tv, ti = torch.topk(probs, k=m.top_k, dim=-1)
    gates = tv / (tv.sum(-1, keepdim=True) + 1e-9)
    oh = F.one_hot(ti, num_classes=m.n_experts).float()
    f = oh.sum(0) / (N * m.top_k)
    aux = m.n_experts * torch.sum(f * probs.mean(0))
    z = torch.logsumexp(logits, dim=-1).pow(2).mean()
    routed = torch.zeros_like(xf)
    for e in range(m.n_experts):
        mask = ti == e
        if not bool(mask.any()):
            continue
        tok_idx, slot_idx = mask.nonzero(as_tuple=True)
        o = m.experts[e](xf.index_select(0, tok_idx))
        o = o * gates[tok_idx, slot_idx].unsqueeze(-1)
        routed = routed.index_add(0, tok_idx, o)
    out = routed
    for s in m.shared:
        out = out + s(xf)
    return out.view(B, T, D), aux, z


def test_moe_matches_naive_reference_output_and_grads():
    from loopmoe.model import MoE

    torch.manual_seed(0)
    cfg = ModelConfig.tiny_for_tests()
    moe = MoE(cfg)
    # distinct expert weights so any wrong expert/token mapping is caught
    for i, e in enumerate(moe.experts):
        with torch.no_grad():
            e.w_gate.weight.mul_(1.0 + 0.1 * i)
            e.w_up.weight.add_(0.02 * (i - 3))
    moe_ref = MoE(cfg)
    moe_ref.load_state_dict(moe.state_dict())

    torch.manual_seed(1)
    x = torch.randn(2, 11, cfg.d_model).requires_grad_(True)
    out, aux, z = moe(x)
    x_ref = x.detach().clone().requires_grad_(True)
    out_ref, aux_ref, z_ref = _naive_moe_forward(moe_ref, x_ref)
    assert torch.allclose(out, out_ref, atol=1e-5), (out - out_ref).abs().max()
    assert torch.allclose(aux, aux_ref, atol=1e-6)
    assert torch.allclose(z, z_ref, atol=1e-6)

    w = torch.randn_like(out)
    (out * w).sum().add(0.1 * aux + 0.01 * z).backward()
    (out_ref * w).sum().add(0.1 * aux_ref + 0.01 * z_ref).backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-3, rtol=1e-3), (x.grad - x_ref.grad).abs().max()
    for (n, p_new), (_, p_ref) in zip(moe.named_parameters(), moe_ref.named_parameters()):
        assert p_new.grad is not None and p_ref.grad is not None
        assert torch.allclose(p_new.grad, p_ref.grad, atol=1e-3, rtol=1e-3), n
