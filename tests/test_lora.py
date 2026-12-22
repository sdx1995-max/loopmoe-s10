"""Tests for switchable LoRA adapters (isolated, zero-init, selectable)."""
import torch

from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE


def _base_model():
    cfg = ModelConfig.tiny_for_tests()
    return LoopMoE(cfg)


def test_lora_zero_init_and_switchable():
    m0 = _base_model()
    m0.eval()
    cfg = ModelConfig.tiny_for_tests()
    cfg.lora_rank = 4
    cfg.lora_names = ("a", "b")
    cfg.lora_active = "a"
    m1 = LoopMoE(cfg)
    missing, unexpected = m1.load_state_dict(m0.state_dict(), strict=False)
    assert not unexpected and all((".lora_a." in k or ".lora_b." in k) for k in missing)
    m1.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    with torch.no_grad():
        base = m0(ids, return_logits=True)[0]
        assert torch.allclose(base, m1(ids, return_logits=True)[0], atol=1e-6)
        # make adapter 'a' non-zero: 'a' changes output, 'b' and None do not
        for blk in m1.blocks:
            blk.attn.lora_b["a_qkv"].normal_(0, 0.05)
            blk.attn.lora_b["a_o"].normal_(0, 0.05)
        out_a = m1(ids, return_logits=True)[0]
        assert not torch.allclose(base, out_a, atol=1e-4)
        m1.set_lora("b")
        assert torch.allclose(base, m1(ids, return_logits=True)[0], atol=1e-6)
        m1.set_lora(None)
        assert torch.allclose(base, m1(ids, return_logits=True)[0], atol=1e-6)


def test_lora_gradients_only_active_adapter():
    cfg = ModelConfig.tiny_for_tests()
    cfg.lora_rank = 4
    cfg.lora_names = ("a", "b")
    cfg.lora_active = "a"
    m = LoopMoE(cfg)
    for p in m.parameters():
        p.requires_grad_(False)
    for n, p in m.named_parameters():
        if ".lora_a." in n or ".lora_b." in n:
            p.requires_grad_(True)
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    m(ids, labels=ids)[1].backward()
    # with B=0 at init only the B matrices of the ACTIVE adapter get gradient
    for n, p in m.named_parameters():
        if not p.requires_grad:
            continue
        g = 0.0 if p.grad is None else float(p.grad.abs().sum())
        if "lora_b.a_" in n:
            assert g > 0, n
        else:
            # adapter 'b' params and the A matrices (B=0) stay untouched
            assert g == 0.0, n


def test_lora_config_roundtrip():
    cfg = ModelConfig.tiny_for_tests()
    cfg.lora_rank = 16
    cfg.lora_names = ("calc_logic", "run_py")
    cfg.lora_active = "calc_logic"
    cfg2 = ModelConfig.from_dict(cfg.to_dict())
    assert cfg2.lora_rank == 16 and tuple(cfg2.lora_names) == ("calc_logic", "run_py")
    assert cfg2.lora_active == "calc_logic"
    # old configs without lora fields stay neutral
    old = {k: v for k, v in cfg.to_dict().items() if not k.startswith("lora_")}
    cfg3 = ModelConfig.from_dict(old)
    assert cfg3.lora_rank == 0 and tuple(cfg3.lora_names) == () and cfg3.lora_active == ""
