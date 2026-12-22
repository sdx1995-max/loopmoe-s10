"""Long-context utilities: load with YaRN/temperature overrides, per-bucket NLL eval."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .checkpoint import apply_ema_shadow, read_checkpoint
from .config import ModelConfig
from .model import LoopMoE

BUCKETS: Tuple[Tuple[int, int], ...] = (
    (0, 512), (512, 1024), (1024, 2048), (2048, 3072),
    (3072, 4096), (4096, 6144), (6144, 8192),
)

LONG_FIELDS = (
    "max_seq_len", "rope_yarn_factor", "rope_yarn_orig_len", "rope_yarn_beta_fast",
    "rope_yarn_beta_slow", "rope_yarn_mscale", "attn_temp_scale", "attn_temp_dynamic",
)


def load_for_long(ckpt: str | Path, overrides: Optional[dict] = None, device: str = "cuda",
                  trainable_only: bool = False, use_ema: bool = True):
    """Build a LoopMoE from a checkpoint applying long-context config overrides."""
    state = read_checkpoint(ckpt, map_location="cpu")
    cfg = ModelConfig.from_dict(state["model_config"])
    for k, v in (overrides or {}).items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.validate()
    model = LoopMoE(cfg)
    model.load_state_dict(state["model"])
    if use_ema and state.get("ema"):
        apply_ema_shadow(model, state["ema"])
    model.to(device)
    model.eval()
    model.gradient_checkpointing = False
    return model, state


def load_val_docs(path: str | Path, n: int = 0) -> List[List[int]]:
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        docs.append([int(x) for x in json.loads(line)["ids"]])
        if n and len(docs) >= n:
            break
    return docs


@torch.no_grad()
def eval_long(model, docs: List[List[int]], max_seq: int = 8192, device: str = "cuda",
              buckets: Tuple[Tuple[int, int], ...] = BUCKETS) -> Dict:
    """Per-token cross-entropy by position bucket (model.eval() expected)."""
    was_training = model.training
    model.eval()
    bsum = {b: 0.0 for b in buckets}
    bcnt = {b: 0 for b in buckets}
    total = 0.0
    cnt = 0
    for ids in docs:
        ids_t = torch.tensor(ids[:max_seq], dtype=torch.long, device=device).unsqueeze(0)
        T = ids_t.shape[1]
        if T < 2:
            continue
        with torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            logits, _ce, _aux, _z = model(ids_t[:, :-1], labels=None, return_logits=True)
        targets = ids_t[0, 1:]
        losses = torch.empty(T - 1, dtype=torch.float32, device=device)
        for a in range(0, T - 1, 1024):
            b = min(T - 1, a + 1024)
            losses[a:b] = F.cross_entropy(logits[0, a:b].float(), targets[a:b], reduction="none")
        l_cpu = losses.float().cpu().tolist()
        total += sum(l_cpu)
        cnt += len(l_cpu)
        for lo, hi in buckets:
            hi2 = min(hi, T - 1)
            if lo < hi2:
                seg = l_cpu[lo:hi2]
                bsum[(lo, hi)] += sum(seg)
                bcnt[(lo, hi)] += len(seg)
        del logits, losses
    out = {"nll": total / max(1, cnt), "ppl": math.exp(min(20.0, total / max(1, cnt))), "tokens": cnt, "buckets": {}}
    for b in buckets:
        if bcnt[b]:
            nll = bsum[b] / bcnt[b]
            out["buckets"][f"{b[0]}-{b[1]}"] = {"nll": round(nll, 4), "ppl": round(math.exp(min(20.0, nll)), 2), "tokens": bcnt[b]}
    model.train(was_training)
    return out


def selective_parameter_groups(model: LoopMoE, include_norms: bool = False):
    """Freeze everything, then unfreeze attention (qkv/o_proj) + router gates.

    Returns (trainable_params_list, summary dict).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    names = []
    for name, p in model.named_parameters():
        keep = (".attn.qkv.weight" in name) or (".attn.o_proj.weight" in name) or (name.endswith(".moe.router.weight"))
        if include_norms and (".attn_norm.weight" in name or name.endswith("final_norm.weight")):
            keep = True
        if keep:
            p.requires_grad_(True)
            trainable.append(p)
            names.append(name)
    total = sum(p.numel() for p in model.parameters())
    ntrain = sum(p.numel() for p in trainable)
    return trainable, {
        "trainable_params": int(ntrain), "total_params": int(total), "trainable_tensors": len(names),
        "names": names, "include_norms": bool(include_norms),
    }
