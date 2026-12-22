"""Model configuration for LoopMoE."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Optional, Tuple


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_heads: int = 8
    n_layers_per_loop: int = 2      # unique transformer blocks
    n_loops: int = 3                # times the blocks are applied
    d_ff: int = 512                 # per-expert hidden size (SwiGLU)
    n_experts: int = 16
    top_k: int = 3
    n_shared: int = 1
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    # ---- long-context RoPE scaling (YaRN) + attention temperature scaling ----
    # All defaults are neutral (rope_yarn_factor=1.0, attn_temp_scale=1.0), so old
    # checkpoints behave identically; a config with max_seq_len=8192 and
    # rope_yarn_factor=8.0 extends the context.
    rope_yarn_factor: float = 1.0        # >1: YaRN interpolation factor (e.g. 8.0 for 8192)
    rope_yarn_orig_len: int = 1024       # trained context length used for the frequency ramp
    rope_yarn_beta_fast: float = 32.0
    rope_yarn_beta_slow: float = 1.0
    rope_yarn_mscale: float = 0.0        # 0 -> auto: 0.1*ln(factor)+1 when factor>1 else 1
    # Dynamic / static NTK-aware base scaling that is ONLY active when
    # seq_len > rope_yarn_orig_len (short contexts are bit-identical to base).
    rope_dynamic_ntk: float = 0.0        # >1: base*= (a*T/orig-(a-1))^(d/(d-2)) for T>orig
    rope_ntk_factor: float = 0.0         # >1: base*= factor^(d/(d-2)) for T>orig
    attn_temp_scale: float = 1.0         # constant attention-logit multiplier (softmax temperature)
    attn_temp_dynamic: float = 0.0       # >0: multiplier 1 + c*ln(T/orig_len) when T > orig_len
    long_adapter_rank: int = 0           # >0: low-rank attention adapter active ONLY when T>orig_len
    # ---- switchable LoRA adapters (lightweight, isolated per skill) ----
    lora_rank: int = 0
    lora_names: Tuple[str, ...] = ()
    lora_active: str = ""
    dropout: float = 0.0
    aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 0.001
    grad_checkpoint: bool = True
    tie_embeddings: bool = True
    init_std: float = 0.02
    norm_eps: float = 1e-6
    # Optional heterogeneous experts: per-routed-expert hidden size and a
    # separate width for the always-on shared expert (None -> uniform d_ff).
    expert_d_ff: Optional[Tuple[int, ...]] = None
    shared_d_ff: Optional[int] = None
    width_aware_aux: bool = False

    # ------------------------------------------------------------------ helpers
    def routed_widths(self) -> Tuple[int, ...]:
        if self.expert_d_ff is not None:
            return tuple(int(x) for x in self.expert_d_ff)
        return tuple([int(self.d_ff)] * int(self.n_experts))

    def shared_width(self) -> int:
        return int(self.shared_d_ff if self.shared_d_ff is not None else self.d_ff)

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")
        if self.top_k < 1 or self.top_k > self.n_experts:
            raise ValueError("top_k must be in [1, n_experts]")
        if self.n_layers_per_loop < 1 or self.n_loops < 1:
            raise ValueError("need at least one block and one loop")
        if self.expert_d_ff is not None:
            if len(self.expert_d_ff) != self.n_experts:
                raise ValueError("expert_d_ff must have length n_experts")
            if any(int(h) < 1 for h in self.expert_d_ff):
                raise ValueError("expert_d_ff entries must be >= 1")
        if self.shared_d_ff is not None and int(self.shared_d_ff) < 1:
            raise ValueError("shared_d_ff must be >= 1")

    # ------------------------------------------------------------ serialization
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        raw = {k: v for k, v in d.items() if k in known}
        if isinstance(raw.get("expert_d_ff"), (list, tuple)):
            raw["expert_d_ff"] = tuple(int(x) for x in raw["expert_d_ff"])
        if isinstance(raw.get("lora_names"), list):
            raw["lora_names"] = tuple(str(x) for x in raw["lora_names"])
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    # ------------------------------------------------------------ size presets
    @classmethod
    def main_run(cls) -> "ModelConfig":
        """~33M total / ~12.6M active parameters, fits RTX 3070 Ti 8GB."""
        return cls(
            vocab_size=8192, d_model=512, n_heads=8, n_layers_per_loop=2, n_loops=3,
            d_ff=512, n_experts=16, top_k=3, n_shared=1, max_seq_len=1024,
        )

    @classmethod
    def main_run_e20(cls) -> "ModelConfig":
        """20 routed experts at the original d_ff (39.35M total / 12.60M active)."""
        return cls(
            vocab_size=8192, d_model=512, n_heads=8, n_layers_per_loop=2, n_loops=3,
            d_ff=512, n_experts=20, top_k=3, n_shared=1, max_seq_len=1024,
        )

    @classmethod
    def main_run_e20_wide(cls) -> "ModelConfig":
        """20 routed experts with 2x wider experts: d_ff=1024 (~72.38M total / ~18.89M active)."""
        return cls(
            vocab_size=8192, d_model=512, n_heads=8, n_layers_per_loop=2, n_loops=3,
            d_ff=1024, n_experts=20, top_k=3, n_shared=1, max_seq_len=1024,
        )

    @classmethod
    def main_run_e10_base(cls) -> "ModelConfig":
        """10 experts x d_ff 2048 (exact concat merge of two 1024 experts), top-2, shared 1024."""
        return cls(
            vocab_size=8192, d_model=512, n_heads=8, n_layers_per_loop=2, n_loops=3,
            d_ff=2048, n_experts=10, top_k=2, n_shared=1, max_seq_len=1024,
            expert_d_ff=(2048,) * 10, shared_d_ff=1024, width_aware_aux=True,
        )

    @classmethod
    def small_fallback(cls) -> "ModelConfig":
        """~25M total / ~11M active parameters (8 routed experts, top-2)."""
        return cls(
            vocab_size=8192, d_model=512, n_heads=8, n_layers_per_loop=2, n_loops=3,
            d_ff=512, n_experts=8, top_k=2, n_shared=1, max_seq_len=1024,
        )

    @classmethod
    def tiny_for_tests(cls) -> "ModelConfig":
        return cls(
            vocab_size=128, d_model=32, n_heads=4, n_layers_per_loop=1, n_loops=2,
            d_ff=32, n_experts=4, top_k=2, n_shared=1, max_seq_len=32,
            grad_checkpoint=False,
        )
