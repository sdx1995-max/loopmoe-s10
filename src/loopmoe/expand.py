"""Warm-start transformations of trained LoopMoE checkpoints.

All transformations are **function-preserving at step 0**:

* :func:`expand_model_state` — grow expert hidden widths (``d_ff`` per expert
  via ``expert_d_ff`` / ``shared_d_ff``) and/or add routed experts.  New
  ``w_gate`` / ``w_up`` rows are random, new ``w_down`` columns are zero so a
  widened expert computes exactly its old output; new experts are clones of
  donor experts (plus small noise) with donor router rows (plus noise).
* :func:`merge_experts_state` — merge two source experts into one wider expert
  by concatenating their SwiGLU hidden units: ``y_new(x) = y_a(x) + y_b(x)``
  exactly (``w_gate=[Ga;Gb]``, ``w_up=[Ua;Ub]``, ``w_down=[Da,Db]``).
* :func:`grow_one_expert` — advance a checkpoint config by widening a single
  expert (returns the new config + state dict for the next continuation run).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .config import ModelConfig
from .model import LoopMoE

_STRUCTURAL_FIELDS = (
    "vocab_size",
    "d_model",
    "n_heads",
    "n_layers_per_loop",
    "n_loops",
    "top_k",
    "n_shared",
    "max_seq_len",
    "rope_theta",
    "tie_embeddings",
)


def _moe_kind(key: str) -> Optional[Tuple[str, str, Optional[int], Optional[str]]]:
    """Classify a state-dict key inside ``blocks.<b>.moe``."""
    parts = key.split(".")
    if len(parts) < 5 or parts[0] != "blocks" or parts[2] != "moe":
        return None
    group = parts[3]
    block = parts[1]
    if group == "router":
        return ("router", block, None, None)
    if group == "experts" and len(parts) >= 6:
        return ("experts", block, int(parts[4]), parts[5])
    if group == "shared" and len(parts) >= 6:
        return ("shared", block, int(parts[4]), parts[5])
    return ("copy", block, None, None)


def _template_keys(cfg: ModelConfig) -> List[str]:
    with torch.device("meta"):
        template = LoopMoE(cfg)
    return list(template.state_dict().keys())


def _widen_expert(
    old: torch.Tensor, param: str, h0: int, h1: int, init_std: float, gen: torch.Generator
) -> torch.Tensor:
    """Function-preserving hidden-size growth for one SwiGLU matrix."""
    if h1 < h0:
        raise ValueError(f"cannot shrink expert width {h0} -> {h1}")
    if h1 == h0:
        return old.clone()
    if param in ("w_gate", "w_up"):
        out = old.new_empty((h1, old.shape[1]))
        out[:h0] = old
        out[h0:] = torch.randn((h1 - h0, old.shape[1]), generator=gen, dtype=old.dtype) * init_std
        return out
    if param == "w_down":
        out = old.new_zeros((old.shape[0], h1))
        out[:, :h0] = old
        return out
    raise ValueError(f"unknown expert parameter {param!r}")


def _check_expandable(old_cfg: ModelConfig, new_cfg: ModelConfig) -> None:
    for field in _STRUCTURAL_FIELDS:
        a, b = getattr(old_cfg, field), getattr(new_cfg, field)
        if a != b:
            raise ValueError(f"cannot expand: field {field!r} differs ({a!r} -> {b!r})")
    if new_cfg.n_experts < old_cfg.n_experts:
        raise ValueError(f"cannot shrink n_experts ({old_cfg.n_experts} -> {new_cfg.n_experts})")
    if new_cfg.shared_width() < old_cfg.shared_width():
        raise ValueError(
            f"cannot shrink shared expert width ({old_cfg.shared_width()} -> {new_cfg.shared_width()})"
        )
    old_w, new_w = old_cfg.routed_widths(), new_cfg.routed_widths()
    if new_cfg.n_experts == old_cfg.n_experts and new_w == old_w:
        raise ValueError("target config is identical to the source config; nothing to expand")


def expand_model_state(
    state: Dict[str, Any],
    target_cfg: ModelConfig,
    *,
    donors: Optional[Sequence[int]] = None,
    expert_noise: float = 0.002,
    router_noise: float = 0.01,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Build a state dict for ``target_cfg`` from a trained checkpoint ``state``.

    Supports heterogeneous per-expert widths (``expert_d_ff`` / ``shared_d_ff``)
    and adding routed experts.  Source weights come from ``state["model"]``.
    """
    old_cfg = ModelConfig.from_dict(state["model_config"])
    target_cfg.validate()
    _check_expandable(old_cfg, target_cfg)
    old_sd = state["model"]
    gen = torch.Generator().manual_seed(int(seed))

    e0, e1 = old_cfg.n_experts, target_cfg.n_experts
    old_w, new_w = old_cfg.routed_widths(), target_cfg.routed_widths()
    old_sh, new_sh = old_cfg.shared_width(), target_cfg.shared_width()
    if donors is None:
        donors = list(range(e0))
    donors = [int(d) % e0 for d in donors]
    if not donors:
        raise ValueError("donors must be non-empty")

    def donor_for(expert_idx: int) -> int:
        return donors[(expert_idx - e0) % len(donors)]

    new_sd: Dict[str, torch.Tensor] = {}
    for key in _template_keys(target_cfg):
        kind = _moe_kind(key)
        if kind is None or kind[0] == "copy":
            if key not in old_sd:
                raise KeyError(f"source checkpoint is missing key {key!r}")
            new_sd[key] = old_sd[key].detach().clone()
            continue
        group, block, idx, param = kind
        if group == "router":
            old = old_sd[key].detach().float()
            if old.shape[0] != e0:
                raise ValueError(f"{key}: expected {e0} routed rows, got {tuple(old.shape)}")
            new = old.new_zeros((e1, old.shape[1]))
            new[:e0] = old
            for e in range(e0, e1):
                noise = torch.randn(old.shape[1], generator=gen, dtype=old.dtype) * router_noise
                new[e] = old[donor_for(e)] + noise
            new_sd[key] = new.to(old_sd[key].dtype)
            continue
        if group == "shared":
            old = old_sd[key].detach().float()
            new_sd[key] = _widen_expert(old, param, old_sh, new_sh, target_cfg.init_std, gen).to(
                old_sd[key].dtype
            )
            continue
        src = idx if idx < e0 else donor_for(idx)
        old_key = f"blocks.{block}.moe.experts.{src}.{param}.weight"
        old = old_sd[old_key].detach().float()
        w = _widen_expert(old, param, old_w[src], new_w[idx], target_cfg.init_std, gen)
        if idx >= e0 and expert_noise > 0 and new_w[idx] > old_w[src]:
            # Clone + small noise on the inherited slice to break symmetry.
            if param == "w_down":
                w[:, : old_w[src]] += torch.randn(w.shape[0], old_w[src], generator=gen, dtype=w.dtype) * expert_noise
            else:
                w[: old_w[src], :] += torch.randn(old_w[src], w.shape[1], generator=gen, dtype=w.dtype) * expert_noise
        new_sd[key] = w.to(old_sd[old_key].dtype)

    return new_sd


def expanded_model_from_state(
    state: Dict[str, Any],
    target_cfg: ModelConfig,
    *,
    donors: Optional[Sequence[int]] = None,
    expert_noise: float = 0.002,
    router_noise: float = 0.01,
    seed: int = 0,
) -> LoopMoE:
    """Return a ``LoopMoE(target_cfg)`` filled with expanded weights."""
    new_sd = expand_model_state(
        state,
        target_cfg,
        donors=donors,
        expert_noise=expert_noise,
        router_noise=router_noise,
        seed=seed,
    )
    model = LoopMoE(target_cfg)
    model.load_state_dict(new_sd)
    return model


def merge_experts_state(
    state: Dict[str, Any],
    target_cfg: ModelConfig,
    pairs: Sequence[Tuple[int, int]],
    *,
    router_mode: str = "mean",
    w_down_scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Merge pairs of source experts into wider experts: ``y_new = y_a + y_b``.

    ``pairs[e] = (a, b)`` is the pair of source expert ids concatenated for
    target expert ``e`` (its width must equal ``width[a] + width[b]``).  Router
    rows are the pair's logits ``mean`` (default) or ``sum``.
    """
    old_cfg = ModelConfig.from_dict(state["model_config"])
    target_cfg.validate()
    for field in _STRUCTURAL_FIELDS:
        if field == "top_k":
            continue  # a merge may change the number of selected experts (e.g. top-3 -> top-2)
        if getattr(old_cfg, field) != getattr(target_cfg, field):
            raise ValueError(f"cannot merge: structural field {field!r} differs")
    if len(pairs) != target_cfg.n_experts:
        raise ValueError(f"expected {target_cfg.n_experts} pairs, got {len(pairs)}")
    old_w, new_w = old_cfg.routed_widths(), target_cfg.routed_widths()
    old_sh, new_sh = old_cfg.shared_width(), target_cfg.shared_width()
    if new_sh < old_sh:
        raise ValueError("cannot shrink shared expert width during merge")
    old_sd = state["model"]
    gen = torch.Generator().manual_seed(0)
    for e, (a, b) in enumerate(pairs):
        if not (0 <= a < old_cfg.n_experts and 0 <= b < old_cfg.n_experts):
            raise ValueError(f"pair {e}: source ids {(a, b)} out of range")
        if old_w[a] + old_w[b] != new_w[e]:
            raise ValueError(
                f"pair {e}: width sum {old_w[a]}+{old_w[b]} != target width {new_w[e]}"
            )
    if router_mode not in ("mean", "sum"):
        raise ValueError(f"unknown router_mode {router_mode!r}")

    new_sd: Dict[str, torch.Tensor] = {}
    for key in _template_keys(target_cfg):
        kind = _moe_kind(key)
        if kind is None or kind[0] == "copy":
            if key not in old_sd:
                raise KeyError(f"source checkpoint is missing key {key!r}")
            new_sd[key] = old_sd[key].detach().clone()
            continue
        group, block, idx, param = kind
        if group == "router":
            old = old_sd[key].detach().float()
            rows = []
            for (a, b) in pairs:
                row = old[a] + old[b]
                rows.append(row * 0.5 if router_mode == "mean" else row)
            new_sd[key] = torch.stack(rows, dim=0).to(old_sd[key].dtype)
            continue
        if group == "shared":
            old = old_sd[key].detach().float()
            new_sd[key] = _widen_expert(old, param, old_sh, new_sh, target_cfg.init_std, gen).to(
                old_sd[key].dtype
            )
            continue
        a, b = pairs[idx]
        ka = f"blocks.{block}.moe.experts.{a}.{param}.weight"
        kb = f"blocks.{block}.moe.experts.{b}.{param}.weight"
        wa = old_sd[ka].detach().float()
        wb = old_sd[kb].detach().float()
        if param == "w_down":
            w = torch.cat([wa, wb], dim=1) * float(w_down_scale)
        else:
            w = torch.cat([wa, wb], dim=0)
        new_sd[key] = w.to(old_sd[ka].dtype)
    return new_sd


def merged_model_from_state(
    state: Dict[str, Any],
    target_cfg: ModelConfig,
    pairs: Sequence[Tuple[int, int]],
    *,
    router_mode: str = "mean",
    w_down_scale: float = 1.0,
) -> LoopMoE:
    new_sd = merge_experts_state(
        state, target_cfg, pairs, router_mode=router_mode, w_down_scale=w_down_scale
    )
    model = LoopMoE(target_cfg)
    model.load_state_dict(new_sd)
    return model


def grow_one_expert(
    state: Dict[str, Any], expert_idx: int, delta: int, *, seed: int = 0
) -> Tuple[ModelConfig, Dict[str, torch.Tensor]]:
    """Return ``(new_cfg, new_model_state_dict)`` with one expert widened by ``delta``."""
    old_cfg = ModelConfig.from_dict(state["model_config"])
    widths = list(old_cfg.routed_widths())
    if not (0 <= int(expert_idx) < len(widths)):
        raise ValueError(f"expert_idx {expert_idx} out of range [0, {len(widths)})")
    if int(delta) <= 0:
        raise ValueError("delta must be positive")
    widths[int(expert_idx)] += int(delta)
    raw = old_cfg.to_dict()
    raw["expert_d_ff"] = tuple(widths)
    raw["shared_d_ff"] = old_cfg.shared_width()
    new_cfg = ModelConfig.from_dict(raw)
    new_sd = expand_model_state(state, new_cfg, seed=seed)
    return new_cfg, new_sd


def save_warm_start_checkpoint(path: str, cfg: ModelConfig, model_state: Dict[str, torch.Tensor], meta: Optional[dict] = None) -> None:
    """Save a trainer-loadable warm-start checkpoint (step 0, no optimizer)."""
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, Any] = {
        "version": 1,
        "kind": "warmstart",
        "step": 0,
        "tokens_seen": 0,
        "model_config": cfg.to_dict(),
        "model": model_state,
        "ema": None,
    }
    if meta:
        state["meta"] = meta
    tmp = out.with_name(out.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(out)
