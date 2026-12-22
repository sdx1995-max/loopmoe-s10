"""Optimizer, learning-rate schedule and EMA helpers for LoopMoE training.

Training uses AdamW on fp32 master weights (bf16 autocast for matmuls), a
warmup-stable-cosine (WSD) LR schedule, gradient clipping and an exponential
moving average of the weights used for evaluation / final release.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch


# ---------------------------------------------------------------- LR schedule
def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.02,
    stable_frac: float = 0.80,
    min_lr_frac: float = 0.10,
) -> float:
    """Warmup-stable-cosine-decay multiplier at optimizer step ``step``.

    * Warmup: linear from ~0 to 1 over the first ``warmup_frac`` of training.
    * Stable: 1.0 until ``stable_frac`` of training.
    * Decay: cosine from 1.0 down to ``min_lr_frac`` over the remainder.
    """
    total = max(1, int(total_steps))
    step = max(0, int(step))
    warmup = int(round(total * warmup_frac)) if warmup_frac > 0 else 0
    stable_end = max(warmup, int(round(total * stable_frac)))
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if step < stable_end:
        return 1.0
    if step >= total:
        return float(min_lr_frac)
    progress = (step - stable_end) / max(1, total - stable_end)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_frac + (1.0 - min_lr_frac) * cosine)


# ------------------------------------------------------------- optimizer groups
def is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    """1-D parameters and norm / loop-conditioning parameters skip weight decay."""
    lname = name.lower()
    if param.ndim < 2:
        return True
    if lname.endswith("norm.weight") or lname.endswith(".bias"):
        return True
    if "loop_emb" in lname or "input_gates" in lname:
        return True
    return False


def build_param_groups(model: torch.nn.Module, weight_decay: float) -> List[dict]:
    decay: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if is_no_decay_param(name, p):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: List[dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay), "name": "decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "name": "no_decay"})
    return groups


def build_optimizer(
    model: torch.nn.Module,
    lr: float = 1.5e-3,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    groups = build_param_groups(model, weight_decay)
    return torch.optim.AdamW(groups, lr=float(lr), betas=tuple(betas), eps=float(eps))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


# ------------------------------------------------------------------------- EMA
class ModelEMA:
    """Exponential moving average of trainable parameters (fp32 shadow copy)."""

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.999,
        update_every: int = 1,
        warmup_updates: int = 10,
    ) -> None:
        self.decay = float(decay)
        self.update_every = max(1, int(update_every))
        self.warmup_updates = max(0, int(warmup_updates))
        self.num_updates = 0
        self._calls = 0
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().clone().float()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def _effective_decay(self) -> float:
        if self.warmup_updates > 0:
            d = min(self.decay, (1.0 + self.num_updates) / (self.warmup_updates + self.num_updates))
        else:
            d = self.decay
        if self.update_every > 1:
            d = d ** self.update_every
        return float(d)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> bool:
        """One optimizer-step call; updates the shadow copy when due."""
        self._calls += 1
        if self._calls % self.update_every != 0:
            return False
        d = self._effective_decay()
        weight = 1.0 - d
        names: List[str] = []
        ends: List[torch.Tensor] = []
        starts: List[torch.Tensor] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            s = self.shadow[name]
            if s.device != p.device:
                s = s.to(p.device)
                self.shadow[name] = s
            names.append(name)
            starts.append(s)
            ends.append(p.detach())
        if starts:
            try:
                torch._foreach_lerp_(starts, ends, weight)
            except (RuntimeError, TypeError):
                for s, e in zip(starts, ends):
                    s.lerp_(e, weight)
        self.num_updates += 1
        return True

    def apply_to(self, model: torch.nn.Module) -> None:
        """Copy the shadow weights into ``model`` in place."""
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "update_every": self.update_every,
            "warmup_updates": self.warmup_updates,
            "num_updates": self.num_updates,
            "calls": self._calls,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.update_every = int(state.get("update_every", self.update_every))
        self.warmup_updates = int(state.get("warmup_updates", self.warmup_updates))
        self.num_updates = int(state.get("num_updates", 0))
        self._calls = int(state.get("calls", 0))
        shadow = state.get("shadow", {})
        for name in list(self.shadow):
            if name in shadow:
                self.shadow[name] = shadow[name].detach().clone().float()
