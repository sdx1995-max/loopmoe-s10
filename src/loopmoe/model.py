"""LoopMoE: a from-scratch looped Mixture-of-Experts transformer language model.

Architecture
------------
* Byte-BPE token embeddings (tied with the LM head), 8192 total vocab.
* ``n_layers_per_loop`` unique blocks applied ``n_loops`` times.
* Before each loop ``t`` a learned loop embedding is added, plus a learned
  elementwise injection of the original token embedding.
* Each block = pre-norm causal self-attention (RoPE, SDPA) + pre-norm MoE FFN.
* MoE = 16 routed SwiGLU experts (top-3, load-balance loss, router z-loss)
  + 1 always-on shared SwiGLU expert, no token dropping.
* Training uses bf16 autocast (parameters stay fp32), gradient checkpointing
  across loop applications, and causal LM cross-entropy.
* Inference supports an incremental KV cache: keys/values are cached per
  (loop, block) pair, which makes causal decoding exact across loops.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import ModelConfig


def _autocast_dtype() -> Optional[torch.dtype]:
    try:
        if torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
    except TypeError:
        if torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
    return None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        if hasattr(F, "rms_norm"):
            # Fused kernel (faster forward + backward on CUDA).
            return F.rms_norm(x, (w.shape[0],), weight=w, eps=self.eps)
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * w


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    device=None,
    yarn_factor: float = 1.0,
    yarn_orig_len: int = 1024,
    yarn_beta_fast: float = 32.0,
    yarn_beta_slow: float = 1.0,
    yarn_mscale: float = 0.0,
):
    """RoPE cos/sin cache; optional YaRN interpolation (factor > 1).

    YaRN (Peng et al., 2023): frequency dimensions whose wavelength is short
    relative to the original window are interpolated by ``1/factor``, long
    wavelengths stay extrapolated, with a ramp between ``beta_fast`` and
    ``beta_slow``.  cos/sin are multiplied by ``mscale`` (attention temperature
    compensation, default 0.1*ln(factor)+1).
    """
    dim = head_dim
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    mscale = 1.0
    factor = float(yarn_factor or 1.0)
    if factor > 1.0001:
        base = float(theta)
        orig = float(max(1, int(yarn_orig_len)))

        def _corr_dim(n_rot: float) -> float:
            return (dim * math.log(orig / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

        low = max(int(math.floor(_corr_dim(float(yarn_beta_fast)))), 0)
        high = min(int(math.ceil(_corr_dim(float(yarn_beta_slow)))), dim - 1)
        if high <= low:
            high = min(low + 1, dim - 1)
        idx = torch.arange(dim // 2, dtype=torch.float32, device=device)
        ramp = torch.clamp((idx - float(low)) / max(1.0, float(high - low)), 0.0, 1.0)
        inv_freq_interp = inv_freq / factor
        inv_freq = inv_freq_interp * (1.0 - ramp) + inv_freq * ramp
        mscale = float(yarn_mscale) if (yarn_mscale and yarn_mscale > 0) else (0.1 * math.log(factor) + 1.0)
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # [T, Dh/2]
    return freqs.cos() * mscale, freqs.sin() * mscale


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q, k: [B, H, T, Dh]; cos, sin: [T, Dh/2] or [B, T, Dh/2]."""
    if cos.dim() == 3:
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
    else:
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
    cos = cos.to(q.dtype)
    sin = sin.to(q.dtype)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_rot = torch.stack((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1).flatten(-2)
    k_rot = torch.stack((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1).flatten(-2)
    return q_rot, k_rot


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj.is_residual_proj = True
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.attn_temp_scale = float(getattr(cfg, "attn_temp_scale", 1.0) or 1.0)
        self.attn_temp_dynamic = float(getattr(cfg, "attn_temp_dynamic", 0.0) or 0.0)
        self.attn_temp_orig_len = float(getattr(cfg, "rope_yarn_orig_len", 1024) or 1024)
        self.long_rank = int(getattr(cfg, "long_adapter_rank", 0) or 0)
        if self.long_rank > 0:
            r = self.long_rank
            D = cfg.d_model
            g = torch.Generator().manual_seed(1234 + int(self.long_rank))
            self.la_qkv_a = nn.Parameter(torch.randn(D, r, generator=g) * 0.01)
            self.la_qkv_b = nn.Parameter(torch.zeros(r, 3 * D))
            self.la_o_a = nn.Parameter(torch.randn(D, r, generator=g) * 0.01)
            self.la_o_b = nn.Parameter(torch.zeros(r, D))
        # switchable LoRA adapters: delta = (x @ A) @ B, B initialized to zero so
        # every adapter is a no-op until trained; LoopMoE.set_lora(name) selects.
        self.lora_rank = int(getattr(cfg, "lora_rank", 0) or 0)
        self.lora_names = tuple(getattr(cfg, "lora_names", ()) or ())
        self.active_lora = str(getattr(cfg, "lora_active", "") or "")
        if self.lora_rank > 0 and self.lora_names:
            r = self.lora_rank
            D = cfg.d_model
            self.lora_a = nn.ParameterDict()
            self.lora_b = nn.ParameterDict()
            for nm in self.lora_names:
                g = torch.Generator().manual_seed(2000 + (sum(ord(ch) for ch in str(nm)) % 100000))
                self.lora_a[f"{nm}_qkv"] = nn.Parameter(torch.randn(D, r, generator=g) * 0.01)
                self.lora_b[f"{nm}_qkv"] = nn.Parameter(torch.zeros(r, 3 * D))
                self.lora_a[f"{nm}_o"] = nn.Parameter(torch.randn(D, r, generator=g) * 0.01)
                self.lora_b[f"{nm}_o"] = nn.Parameter(torch.zeros(r, D))

    def _eff_scale(self, T: int) -> float:
        sc = self.scale * self.attn_temp_scale
        if self.attn_temp_dynamic > 0 and T > self.attn_temp_orig_len:
            sc = sc * (1.0 + self.attn_temp_dynamic * math.log(float(T) / self.attn_temp_orig_len))
        return float(sc)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        B, T, D = x.shape
        past_len = int(past_kv[0].shape[2]) if past_kv is not None else 0
        use_long = self.long_rank > 0 and (T + past_len) > self.attn_temp_orig_len
        qkv = self.qkv(x)
        if use_long:
            qkv = qkv + torch.matmul(torch.matmul(x, self.la_qkv_a.to(x.dtype)), self.la_qkv_b.to(x.dtype))
        lora = self.active_lora
        if self.lora_rank > 0 and lora:
            lka = f"{lora}_qkv"
            if lka in self.lora_a:
                qkv = qkv + torch.matmul(torch.matmul(x, self.lora_a[lka].to(x.dtype)), self.lora_b[lka].to(x.dtype))
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, k, cos, sin)

        present = None
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        if return_kv:
            present = (k, v)

        p = self.dropout if self.training else 0.0
        scale = self._eff_scale(int(k.shape[2]))
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=p, scale=scale)
        elif past_kv is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=(T > 1), scale=scale)
        elif T == 1:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False, scale=scale)
        else:
            # General chunked decoding with cache: build causal mask over total length.
            total = k.shape[2]
            mask = torch.ones(T, total, dtype=torch.bool, device=x.device).tril(total - T)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.o_proj(out)
        if use_long:
            out = out + torch.matmul(torch.matmul(out, self.la_o_a.to(out.dtype)), self.la_o_b.to(out.dtype))
        if self.lora_rank > 0 and lora:
            lko = f"{lora}_o"
            if lko in self.lora_a:
                out = out + torch.matmul(torch.matmul(out, self.lora_a[lko].to(out.dtype)), self.lora_b[lko].to(out.dtype))
        return (out, present) if return_kv else out


class SwiGLU(nn.Module):
    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_in, d_hidden, bias=False)
        self.w_up = nn.Linear(d_in, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_in, bias=False)
        self.w_down.is_residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.expert_widths: Tuple[int, ...] = tuple(cfg.routed_widths())
        self.shared_width = int(cfg.shared_width())
        self.experts = nn.ModuleList([SwiGLU(cfg.d_model, h) for h in self.expert_widths])
        self.shared = nn.ModuleList([SwiGLU(cfg.d_model, self.shared_width) for _ in range(cfg.n_shared)])
        self.width_aware_aux = bool(cfg.width_aware_aux)
        # Group routed experts by hidden width (heterogeneous GPU kernels run one
        # padded batched GEMM per width bucket; uniform models have one bucket).
        buckets: Dict[int, List[int]] = {}
        for e, h in enumerate(self.expert_widths):
            buckets.setdefault(int(h), []).append(e)
        self._buckets: List[Tuple[int, List[int]]] = [(h, ids) for h, ids in sorted(buckets.items())]
        # Optional routing statistics (for analysis / the dashboard); off by default.
        self.collect_stats = False
        self._stats: Dict[Any, Dict[str, Any]] = {}
        self._stats_key: Any = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        orig_dtype = x.dtype
        x_flat = x.reshape(B * T, D)
        N = x_flat.shape[0]
        E, K = self.n_experts, self.top_k
        device = x.device

        # Router always runs in fp32 for stable gates and losses.
        logits = F.linear(x_flat.float(), self.router.weight.float())
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=K, dim=-1)
        gates = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        flat_e = topk_idx.reshape(-1)  # [M] expert id per (token, slot)
        M = flat_e.numel()
        counts = torch.bincount(flat_e, minlength=E)

        # Load-balancing auxiliary loss (Switch-style) and router z-loss.
        # With width_aware_aux the load is compute (tokens x hidden width) so a
        # wider expert is selected for fewer tokens instead of hogging traffic.
        if self.width_aware_aux:
            widths = x.new_tensor([float(h) for h in self.expert_widths])
            cost = counts.float() * widths
            f = cost / cost.sum().clamp_min(1e-9)
        else:
            f = counts.float() / (N * K)  # [E], sums to 1
        P = probs.mean(dim=0)
        aux_loss = E * torch.sum(f * P)
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()

        if self.collect_stats and not torch.is_grad_enabled():
            key = self._stats_key
            acc = self._stats.get(key)
            if acc is None:
                acc = {
                    "counts": torch.zeros(E, dtype=torch.float64),
                    "gate_mass": torch.zeros(E, dtype=torch.float64),
                    "tokens": 0,
                    "calls": 0,
                }
                self._stats[key] = acc
            acc["counts"] += counts.detach().to("cpu", torch.float64)
            gate_mass = x_flat.new_zeros(E, dtype=torch.float32).index_add_(
                0, flat_e, gates.reshape(-1).detach().float()
            )
            acc["gate_mass"] += gate_mass.to("cpu", torch.float64)
            acc["tokens"] += int(N)
            acc["calls"] += 1

        gates_cast = gates.to(orig_dtype)
        gates_flat = gates_cast.reshape(-1)
        token_ids_all = torch.div(
            torch.arange(M, device=device), K, rounding_mode="floor"
        )
        routed = x_flat.new_zeros(N, D)

        # One padded batched GEMM per width bucket (single bucket for uniform MoE).
        for width, bucket_ids in self._buckets:
            lookup = torch.full((E,), -1, dtype=torch.long, device=device)
            for local, e in enumerate(bucket_ids):
                lookup[e] = local
            loc_all = lookup[flat_e]
            sel = loc_all >= 0
            if not bool(sel.any()):
                continue
            sel_idx = torch.nonzero(sel, as_tuple=True)[0]
            le = loc_all.index_select(0, sel_idx)  # local expert id per selected assignment
            M_b = le.numel()
            Eb = len(bucket_ids)
            counts_b = torch.bincount(le, minlength=Eb)
            max_c = max(1, int(counts_b.max().item()))
            offsets = torch.cumsum(counts_b, dim=0) - counts_b
            order = torch.argsort(le)
            le_sorted = le.index_select(0, order)
            pos = torch.arange(M_b, device=device) - offsets.index_select(0, le_sorted)
            dst = le_sorted * max_c + pos
            tok_ids = token_ids_all.index_select(0, sel_idx).index_select(0, order)
            x_sorted = x_flat.index_select(0, tok_ids)
            x_pad = x_flat.new_zeros(Eb * max_c, D).index_copy(0, dst, x_sorted)
            xp = x_pad.view(Eb, max_c, D)
            experts_b = [self.experts[e] for e in bucket_ids]
            H = int(width)
            wgu = torch.stack(
                [torch.cat([e.w_gate.weight, e.w_up.weight], dim=0) for e in experts_b]
            ).to(orig_dtype).transpose(1, 2)  # [Eb, D, 2H]
            wd = torch.stack([e.w_down.weight for e in experts_b]).to(orig_dtype).transpose(1, 2)
            gate, up = torch.bmm(xp, wgu).split(H, dim=-1)
            act = F.silu(gate) * up
            down = torch.bmm(act, wd)  # [Eb, max_c, D]
            y_sorted = down.reshape(Eb * max_c, D).index_select(0, dst)
            slot_gates = gates_flat.index_select(0, sel_idx).index_select(0, order).unsqueeze(-1)
            routed = routed.index_add(0, tok_ids, y_sorted * slot_gates)

        out = routed
        for shared in self.shared:
            out = out + shared(x_flat)
        out = out.to(orig_dtype).view(B, T, D)
        return out, aux_loss, z_loss


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.moe = MoE(cfg)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv=None,
        return_kv: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        if return_kv:
            attn_out, present = self.attn(
                self.attn_norm(x), cos, sin, past_kv=past_kv, return_kv=True, attn_mask=attn_mask
            )
        else:
            attn_out = self.attn(
                self.attn_norm(x), cos, sin, past_kv=past_kv, attn_mask=attn_mask
            )
            present = None
        h = x + self.resid_dropout(attn_out.to(x.dtype))
        moe_out, aux, z = self.moe(self.ffn_norm(h))
        h = h + self.resid_dropout(moe_out.to(x.dtype))
        if return_kv:
            return h, aux, z, present
        return h, aux, z


class LoopMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers_per_loop)])
        self.loop_emb = nn.Parameter(torch.zeros(cfg.n_loops, cfg.d_model))
        self.input_gates = nn.Parameter(torch.zeros(cfg.n_loops, cfg.d_model))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        cos, sin = build_rope_cache(
            cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta,
            yarn_factor=getattr(cfg, "rope_yarn_factor", 1.0),
            yarn_orig_len=getattr(cfg, "rope_yarn_orig_len", 1024),
            yarn_beta_fast=getattr(cfg, "rope_yarn_beta_fast", 32.0),
            yarn_beta_slow=getattr(cfg, "rope_yarn_beta_slow", 1.0),
            yarn_mscale=getattr(cfg, "rope_yarn_mscale", 0.0),
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()
        self.gradient_checkpointing = bool(cfg.grad_checkpoint)
        self.collect_routing = False
        self.lora_active = str(getattr(cfg, "lora_active", "") or "")
        for _blk in self.blocks:
            _blk.attn.active_lora = self.lora_active

    def set_lora(self, name=None) -> None:
        """Activate a named LoRA adapter (or None/'' to disable all)."""
        self.lora_active = str(name or "")
        for blk in self.blocks:
            blk.attn.active_lora = self.lora_active

    def _init_weights(self) -> None:
        cfg = self.cfg
        n_apps = cfg.n_layers_per_loop * cfg.n_loops
        resid_std = cfg.init_std / math.sqrt(2.0 * n_apps)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                std = resid_std if getattr(module, "is_residual_proj", False) else cfg.init_std
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=cfg.init_std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
        nn.init.normal_(self.loop_emb, mean=0.0, std=cfg.init_std)
        nn.init.zeros_(self.input_gates)
        self._tie_if_needed()

    def _tie_if_needed(self) -> None:
        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

    # ------------------------------------------------------------------ helpers
    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and not self.cfg.tie_embeddings:
            n -= self.token_emb.weight.numel() + self.lm_head.weight.numel()
        elif non_embedding:
            n -= self.token_emb.weight.numel()
        return n

    def num_active_parameters(self) -> int:
        """Approximate parameters used per forward token (unique weights)."""
        cfg = self.cfg
        widths = cfg.routed_widths()
        avg_routed = sum(widths) / max(1, len(widths))
        shared_total = cfg.n_shared * cfg.shared_width()
        per_block = (
            4 * cfg.d_model * cfg.d_model
            + cfg.d_model * cfg.n_experts
            + cfg.top_k * 3 * cfg.d_model * avg_routed
            + 3 * cfg.d_model * shared_total
        )
        emb = cfg.vocab_size * cfg.d_model
        return int(round(emb + cfg.n_layers_per_loop * per_block))

    def param_breakdown(self) -> Dict[str, int]:
        return {
            "token_embedding": self.token_emb.weight.numel(),
            "lm_head": 0 if self.cfg.tie_embeddings else self.lm_head.weight.numel(),
            "blocks": sum(p.numel() for p in self.blocks.parameters()),
            "loop_emb_and_gates": self.loop_emb.numel() + self.input_gates.numel(),
            "norms": sum(p.numel() for p in self.final_norm.parameters())
            + sum(m.weight.numel() for m in self.modules() if isinstance(m, RMSNorm)) - self.final_norm.weight.numel(),
            "total": self.num_parameters(),
            "active_approx": self.num_active_parameters(),
        }

    def _run_block(self, block_idx: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return self.blocks[block_idx](h, cos, sin)

    # ------------------------------------------------------ routing analysis
    def set_routing_stats(self, enabled: bool = True) -> None:
        """Turn expert-routing statistics collection on/off (inference only)."""
        self.collect_routing = bool(enabled)
        for block in self.blocks:
            block.moe.collect_stats = bool(enabled)
            if not enabled:
                block.moe._stats = {}

    def reset_routing_stats(self) -> None:
        for block in self.blocks:
            block.moe._stats = {}

    def routing_stats(self) -> Dict[str, Any]:
        """Summarise collected expert routing per block and per (loop, block)."""
        cfg = self.cfg
        E = cfg.n_experts

        def _shares(vals: List[float]) -> List[float]:
            s = float(sum(vals)) or 1.0
            return [v / s for v in vals]

        blocks_out: Dict[str, Any] = {}
        total_c = [0.0] * E
        total_g = [0.0] * E
        total_tokens = 0
        total_calls = 0
        for j, block in enumerate(self.blocks):
            moe = block.moe
            per_loop: Dict[str, Any] = {}
            bc = [0.0] * E
            bg = [0.0] * E
            bt = 0
            bcalls = 0
            for key, acc in sorted(moe._stats.items(), key=lambda kv: str(kv[0])):
                c = [float(x) for x in acc["counts"].tolist()]
                gmass = [float(x) for x in acc["gate_mass"].tolist()]
                t = int(acc["tokens"])
                per_loop[str(key)] = {
                    "counts": [int(round(x)) for x in c],
                    "share": _shares(c),
                    "gate_mass": gmass,
                    "gate_share": _shares(gmass),
                    "tokens": t,
                    "calls": int(acc["calls"]),
                }
                for e in range(E):
                    bc[e] += c[e]
                    bg[e] += gmass[e]
                bt += t
                bcalls += int(acc["calls"])
            blocks_out[f"block{j}"] = {
                "per_loop": per_loop,
                "counts": [int(round(x)) for x in bc],
                "share": _shares(bc),
                "gate_share": _shares(bg),
                "tokens": bt,
                "calls": bcalls,
            }
            for e in range(E):
                total_c[e] += bc[e]
                total_g[e] += bg[e]
            total_tokens += bt
            total_calls += bcalls
        return {
            "n_loops": int(cfg.n_loops),
            "n_layers_per_loop": int(cfg.n_layers_per_loop),
            "n_experts": int(E),
            "top_k": int(cfg.top_k),
            "n_shared": int(cfg.n_shared),
            "blocks": blocks_out,
            "overall": {
                "counts": [int(round(x)) for x in total_c],
                "share": _shares(total_c),
                "gate_share": _shares(total_g),
                "tokens": int(total_tokens),
                "calls": int(total_calls),
            },
        }

    def _rope_cos_sin(self, positions: torch.Tensor, seq_len: int):
        """Cos/sin for ``positions`` under the configured extension scheme.

        With rope_dynamic_ntk / rope_ntk_factor the base is scaled ONLY when
        ``seq_len > rope_yarn_orig_len``; for short contexts the precomputed
        base-theta buffers are returned unchanged (bit-identical to base).
        """
        cfg = self.cfg
        orig = float(getattr(cfg, "rope_yarn_orig_len", 1024) or 1024)
        dyn = float(getattr(cfg, "rope_dynamic_ntk", 0.0) or 0.0)
        ntk = float(getattr(cfg, "rope_ntk_factor", 0.0) or 0.0)
        if seq_len > orig and (dyn > 1.0001 or ntk > 1.0001):
            d = cfg.d_model // cfg.n_heads
            expo = float(d) / float(max(1, d - 2))
            if dyn > 1.0001:
                mult = (dyn * (float(seq_len) / orig) - (dyn - 1.0)) ** expo
            else:
                mult = ntk ** expo
            theta = float(cfg.rope_theta) * mult
            inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=positions.device) / d))
            freqs = positions.float().unsqueeze(-1) * inv
            return freqs.cos(), freqs.sin()
        return self.rope_cos[positions], self.rope_sin[positions]

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(input_ids)
        dt = _autocast_dtype()
        if dt is not None:
            x = x.to(dt)
        return x

    def _prepare_hidden(self, x: torch.Tensor, x0: torch.Tensor, loop: int) -> torch.Tensor:
        dt = x.dtype
        return x + self.loop_emb[loop].to(dt) + self.input_gates[loop].to(dt) * x0

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ):
        """Standard training/eval forward.

        Returns ``(logits_or_none, ce_loss_or_none, aux_loss, z_loss)``.
        """
        B, T = input_ids.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}")
        cos, sin = self._rope_cos_sin(torch.arange(T, device=input_ids.device), T)
        x0 = self._embed(input_ids)
        x = x0
        total_aux = torch.zeros((), device=x.device, dtype=torch.float32)
        total_z = torch.zeros((), device=x.device, dtype=torch.float32)
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        n_apps = 0
        for loop in range(self.cfg.n_loops):
            h = self._prepare_hidden(x, x0, loop)
            for j in range(self.cfg.n_layers_per_loop):
                if self.collect_routing:
                    self.blocks[j].moe._stats_key = loop
                if use_ckpt:
                    h, aux, z = grad_checkpoint(self._run_block, j, h, cos, sin, use_reentrant=False)
                else:
                    h, aux, z = self._run_block(j, h, cos, sin)
                total_aux = total_aux + aux.float()
                total_z = total_z + z.float()
                n_apps += 1
            x = h
        total_aux = total_aux / max(1, n_apps)
        total_z = total_z / max(1, n_apps)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        ce = None
        if labels is not None:
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
        if return_logits:
            return logits, ce, total_aux, total_z
        return None, ce, total_aux, total_z

    # ------------------------------------------------------------- KV cache API
    def init_cache(self) -> List[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]]:
        return [[None for _ in range(self.cfg.n_layers_per_loop)] for _ in range(self.cfg.n_loops)]

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        cache: List[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        start_pos: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """Run one chunk (prefill T>1 or a single token T=1) with KV cache.

        ``start_pos`` is the position index of the first input token in the full
        sequence (ignored when ``position_ids`` [B, T] is given).  With an
        ``attention_mask`` [B, past+T] (1 = real key token, 0 = pad) a padded /
        batched causal mask is applied.  Returns ``(logits [B,T,V], cache)``.
        """
        B, T = input_ids.shape
        past_len = 0
        found = False
        if cache is not None:
            for loop_cache in cache:
                for entry in loop_cache:
                    if entry is not None:
                        past_len = int(entry[0].shape[2])
                        found = True
                        break
                if found:
                    break
        total_len = past_len + T
        if position_ids is not None:
            if int(position_ids.max()) >= self.cfg.max_seq_len or int(position_ids.min()) < 0:
                raise ValueError("position_ids out of range for max_seq_len")
            cos, sin = self._rope_cos_sin(position_ids, total_len)
        else:
            end_pos = start_pos + T
            if start_pos < 0 or end_pos > self.cfg.max_seq_len:
                raise ValueError(f"position {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")
            pos = torch.arange(start_pos, end_pos, dtype=torch.long, device=input_ids.device)
            cos, sin = self._rope_cos_sin(pos, total_len)
        attn_mask = None
        if attention_mask is not None:
            if attention_mask.shape[1] < total_len:
                raise ValueError("attention_mask shorter than total key length")
            key_valid = attention_mask[:, :total_len].bool()
            causal = torch.ones(T, total_len, dtype=torch.bool, device=input_ids.device).tril(diagonal=past_len)
            attn_mask = key_valid[:, None, None, :] & causal[None, None, :, :]

        x0 = self._embed(input_ids)
        x = x0
        new_cache: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
        for loop in range(self.cfg.n_loops):
            h = self._prepare_hidden(x, x0, loop)
            loop_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for j in range(self.cfg.n_layers_per_loop):
                past = cache[loop][j] if cache is not None else None
                if self.collect_routing:
                    self.blocks[j].moe._stats_key = loop
                h, _aux, _z, present = self.blocks[j](
                    h, cos, sin, past_kv=past, return_kv=True, attn_mask=attn_mask
                )
                loop_cache.append(present)
            new_cache.append(loop_cache)
            x = h
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits, new_cache

    # ---------------------------------------------------------------- sampling
    def _gen_autocast(self):
        if self.token_emb.weight.is_cuda:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def generate_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 64,
        eos_id: Optional[int] = None,
        pad_id: int = 0,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        generator: Optional[torch.Generator] = None,
        logits_processor: Optional[Callable[[torch.Tensor, List[List[int]]], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched left-padded causal generation with KV cache.

        ``input_ids`` [B, T] holds left-padded prompts; ``attention_mask`` [B, T]
        is 1 for real prompt tokens and 0 for pad (an all-ones mask is assumed
        when omitted).  Returns ``(new_ids [B, max_new_tokens], new_mask [B,
        max_new_tokens])`` where ``new_mask`` marks positions generated before
        the row finished (the EOS token itself is included with mask 1).
        """
        was_training = self.training
        self.eval()
        try:
            B, T = input_ids.shape
            device = input_ids.device
            if attention_mask is None:
                attention_mask = torch.ones((B, T), dtype=torch.bool, device=device)
            else:
                attention_mask = attention_mask.bool()
            if T + max_new_tokens > self.cfg.max_seq_len:
                raise ValueError("prompt + max_new_tokens exceeds max_seq_len")
            position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            out_ids = torch.full((B, max_new_tokens), int(pad_id), dtype=torch.long, device=device)
            out_mask = torch.zeros((B, max_new_tokens), dtype=torch.bool, device=device)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            cur_mask = attention_mask
            cur_pos = position_ids[:, -1] + 1
            ctx = self._gen_autocast()
            with ctx:
                logits, cache = self.forward_with_cache(
                    input_ids, self.init_cache(), start_pos=0,
                    attention_mask=cur_mask, position_ids=position_ids,
                )
            next_logits = logits[:, -1, :].float()
            gen_lists: List[List[int]] = [[] for _ in range(B)]
            for step in range(max_new_tokens):
                step_logits = next_logits
                if logits_processor is not None:
                    step_logits = logits_processor(step_logits, gen_lists)
                next_id = sample_from_logits(step_logits, temperature, top_k, top_p, generator)
                next_id = next_id.masked_fill(finished, int(pad_id))
                out_ids[:, step] = next_id
                out_mask[:, step] = ~finished
                if logits_processor is not None:
                    chosen = next_id.tolist()
                    for b in range(B):
                        if not bool(finished[b]):
                            gen_lists[b].append(int(chosen[b]))
                if eos_id is not None:
                    finished = finished | (next_id == int(eos_id))
                if step == max_new_tokens - 1 or (eos_id is not None and bool(finished.all())):
                    break
                cur_mask = torch.cat(
                    [cur_mask, torch.ones((B, 1), dtype=torch.bool, device=device)], dim=1
                )
                pos_step = cur_pos[:, None]
                cur_pos = cur_pos + 1
                with ctx:
                    logits, cache = self.forward_with_cache(
                        next_id[:, None], cache, attention_mask=cur_mask, position_ids=pos_step
                    )
                next_logits = logits[:, -1, :].float()
            return out_ids, out_mask
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: float = 0.95,
        eos_id: Optional[int] = None,
        use_cache: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Autoregressive sampling.  Returns full token ids [B, T_new]."""
        was_training = self.training
        self.eval()
        ctx = self._gen_autocast()
        try:
            ids = input_ids
            if use_cache:
                with ctx:
                    logits, cache = self.forward_with_cache(ids, self.init_cache(), start_pos=0)
                generated = ids
                for _ in range(max_new_tokens):
                    next_logits = logits[:, -1, :].float()
                    next_id = sample_from_logits(next_logits, temperature, top_k, top_p, generator)
                    generated = torch.cat([generated, next_id[:, None]], dim=1)
                    if eos_id is not None and bool((next_id == eos_id).all()):
                        break
                    if generated.shape[1] >= self.cfg.max_seq_len:
                        break
                    with ctx:
                        logits, cache = self.forward_with_cache(
                            next_id[:, None], cache, start_pos=generated.shape[1] - 1
                        )
                return generated
            generated = ids
            for _ in range(max_new_tokens):
                seq = generated[:, -self.cfg.max_seq_len:]
                with ctx:
                    logits, *_ = self.forward(seq, return_logits=True)
                next_id = sample_from_logits(logits[:, -1, :].float(), temperature, top_k, top_p, generator)
                generated = torch.cat([generated, next_id[:, None]], dim=1)
                if eos_id is not None and bool((next_id == eos_id).all()):
                    break
            return generated
        finally:
            self.train(was_training)


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: float = 0.95,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample next token ids from [B, V] float32 logits."""
    if temperature is None or temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = cum - probs > top_p
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=generator)
        next_id = sorted_idx.gather(-1, choice).squeeze(-1)
        return next_id
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
