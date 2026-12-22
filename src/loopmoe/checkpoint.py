"""Checkpoint helpers shared by pretraining, SFT, STaR and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from .config import ModelConfig
from .model import LoopMoE


def read_checkpoint(path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def apply_ema_shadow(model: torch.nn.Module, ema_state: Optional[Dict[str, Any]]) -> int:
    """Copy EMA shadow weights into ``model`` in place; returns params copied."""
    if not ema_state:
        return 0
    shadow = ema_state.get("shadow", ema_state) if isinstance(ema_state, dict) else {}
    applied = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            src = shadow.get(name)
            if src is not None:
                p.copy_(src.to(device=p.device, dtype=p.dtype))
                applied += 1
    return applied


def model_from_state(
    state: Dict[str, Any],
    device: str = "cpu",
    use_ema: bool = False,
    n_loops: Optional[int] = None,
    grad_checkpoint: bool = False,
) -> Tuple[LoopMoE, Dict[str, Any]]:
    """Build a LoopMoE from a checkpoint state dict.

    ``n_loops`` overrides the number of loop iterations at inference time
    (loop ablation): weights are loaded for the original architecture and only
    ``model.cfg.n_loops`` is changed, so shorter loop counts reuse the first
    loop embeddings/gates.  ``use_ema`` applies the EMA shadow if present.
    """
    cfg = ModelConfig.from_dict(state["model_config"])
    model = LoopMoE(cfg)
    model.load_state_dict(state["model"])
    if use_ema and state.get("ema"):
        applied = apply_ema_shadow(model, state["ema"])
        if applied == 0:
            raise ValueError("checkpoint has EMA data but no shadow weights matched parameters")
    if n_loops is not None:
        k = int(n_loops)
        if k < 1 or k > cfg.n_loops:
            raise ValueError(f"n_loops must be in [1, {cfg.n_loops}], got {k}")
        model.cfg.n_loops = k
    model.gradient_checkpointing = bool(grad_checkpoint)
    model.to(device)
    model.eval()
    return model, state


def load_model(
    path: str | Path,
    device: str = "cpu",
    use_ema: bool = False,
    n_loops: Optional[int] = None,
    grad_checkpoint: bool = False,
) -> Tuple[LoopMoE, Dict[str, Any]]:
    state = read_checkpoint(path, map_location="cpu")
    if "model" not in state or "model_config" not in state:
        raise ValueError(f"{path} is not a LoopMoE checkpoint")
    return model_from_state(
        state, device=device, use_ema=use_ema, n_loops=n_loops, grad_checkpoint=grad_checkpoint
    )
