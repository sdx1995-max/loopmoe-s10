"""Selective GRPO (group-relative policy optimization) with verifiable rewards.

Designed for the 8 GB RTX 3070 Ti budget on the 20-expert s10 model:

* only a subset of parameters is trainable (default: routed experts 0,1,2 +
  the two block routers = ~28.3M trainable params on the 144.7M model);
* a frozen reference copy of the policy provides the per-token KL penalty;
* prompts come from verifiable synthetic categories (logic_truth,
  logic_knights, code_output — medium/hard), each sampled ``group_size``
  completions at temperature; the binary reward is 1 iff the exact final
  answer matches the reference (structured verifier for logic_knights) and the
  completion was not truncated at ``max_new_tokens``;
* groups whose rewards have zero variance are skipped and resampled
  (dynamic sampling);
* loss per sequence: ``-A_i * mean_t log pi(y_t) + kl_beta * mean_t KL(pi||ref)
  + aux_coef * aux`` with group-normalised advantage ``A_i``.  There is a
  single inner update per rollout batch, so the policy ratio is exactly 1 at
  update time (REINFORCE with group baseline / one-epoch GRPO).
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .adaptive import exact_match, extract_answer
from .expand import save_warm_start_checkpoint
from .model import LoopMoE
from .sft import PLAIN_TEMPLATE

DEFAULT_MIX: Tuple[Tuple[str, float, Tuple[str, ...]], ...] = (
    ("logic_truth", 0.40, ("medium", "hard")),
    ("logic_knights", 0.35, ("medium", "hard")),
    ("code_output", 0.25, ("medium", "hard")),
)

# Hard-heavy variant (70% hard / 30% medium within each category): harder
# prompts have lower pass@G so dynamic sampling skips far fewer groups.
HARD70_MIX: Tuple[Tuple[str, float, Tuple[str, ...]], ...] = (
    ("logic_truth", 0.28, ("hard",)),
    ("logic_truth", 0.12, ("medium",)),
    ("logic_knights", 0.245, ("hard",)),
    ("logic_knights", 0.105, ("medium",)),
    ("code_output", 0.175, ("hard",)),
    ("code_output", 0.075, ("medium",)),
)

MIX_PRESETS = {"default": DEFAULT_MIX, "hard70": HARD70_MIX}


@dataclass
class GRPOConfig:
    group_size: int = 8
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    max_new_tokens: int = 768
    prompt_max_tokens: int = 220
    kl_beta: float = 0.02
    aux_coef: float = 0.002
    lr: float = 1e-5
    weight_decay: float = 0.0
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    prompts_per_batch: int = 4
    max_skip_attempts: int = 8
    seed: int = 0
    grad_checkpoint: bool = True
    use_autocast: bool = True
    expert_indices: Tuple[int, ...] = (0, 1, 2)
    routers: bool = True
    ckpt_every: int = 10
    routing_every: int = 1
    mix: Tuple[Tuple[str, float, Tuple[str, ...]], ...] = field(default_factory=lambda: DEFAULT_MIX)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------ trainable subset
def configure_trainable(
    model: LoopMoE,
    expert_indices: Sequence[int] = (0, 1, 2),
    routers: bool = True,
) -> Dict[str, Any]:
    """Freeze everything except the selected routed experts and the routers."""
    n_experts = model.cfg.n_experts
    idxs = [int(i) for i in expert_indices]
    if any(i < 0 or i >= n_experts for i in idxs):
        raise ValueError(f"expert_indices {idxs} out of range [0, {n_experts})")
    for _name, p in model.named_parameters():
        p.requires_grad_(False)
    trainable: List[torch.nn.Parameter] = []
    for blk in model.blocks:
        if routers:
            w = blk.moe.router.weight
            w.requires_grad_(True)
            trainable.append(w)
        for e in idxs:
            for p in blk.moe.experts[e].parameters():
                p.requires_grad_(True)
                trainable.append(p)
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": int(n_train),
        "total_params": int(n_total),
        "frozen_params": int(n_total - n_train),
        "trainable_tensors": len(trainable),
    }


# ------------------------------------------------------------------- rewards
_KNIGHT_RE = re.compile(r"([a-z]+)\s+is\s+a\s+(knight|knave)")


def _parse_knights(answer: str) -> Optional[Dict[str, str]]:
    pairs = _KNIGHT_RE.findall((answer or "").lower())
    if not pairs:
        return None
    out: Dict[str, str] = {}
    for name, role in pairs:
        if name in out and out[name] != role:
            return None
        out[name] = role
    return out


def knights_match(text: str, gold: str) -> bool:
    """Order/punctuation-insensitive verifier for logic_knights answers."""
    gold_map = _parse_knights(gold)
    if not gold_map:
        return False
    pred_map = _parse_knights(extract_answer(text))
    if pred_map is None:
        return False
    return pred_map == gold_map


def reward_for(category: str, text: str, gold: str, truncated: bool = False) -> float:
    """Strict binary verifiable reward; truncated or empty completions score 0."""
    if truncated:
        return 0.0
    if not text or not text.strip():
        return 0.0
    if category == "logic_knights":
        return 1.0 if knights_match(text, gold) else 0.0
    return 1.0 if exact_match(extract_answer(text), gold) else 0.0


def group_advantages(rewards: Sequence[float]) -> Optional[List[float]]:
    """Zero-mean unit-std advantages, or None when the group has no variance."""
    n = len(rewards)
    if n == 0:
        return None
    if max(rewards) == min(rewards):
        return None
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(max(var, 0.0))
    return [(r - mean) / (std + 1e-6) for r in rewards]


# ----------------------------------------------------------------- prompts
class PromptPool:
    """Endless stream of fresh verifiable prompts from the configured mix."""

    def __init__(self, tokenizer, cfg: GRPOConfig):
        from .synthetic import registry

        self._registry = registry
        self.tok = tokenizer
        self.cfg = cfg
        self.rng = random.Random(int(cfg.seed) * 13 + 12345)
        self.entries = list(cfg.mix)
        self.weights = [float(w) for _, w, _ in self.entries]
        self.iters: Dict[int, Any] = {}
        self.seen: set = set()

    def _make_iter(self, idx: int):
        cat, _w, diffs = self.entries[idx]
        return self._registry.iter_examples(
            {cat: 1.0}, count=10**8,
            seed=int(self.cfg.seed) * 13 + idx * 997 + 5, difficulties=list(diffs),
        )

    def _next_prompt(self, idx: int) -> Dict[str, Any]:
        cat, _w, _diffs = self.entries[idx]
        for _ in range(300):
            it = self.iters.get(idx)
            if it is None:
                it = self._make_iter(idx)
                self.iters[idx] = it
            try:
                ex = next(it)
            except StopIteration:
                self.iters[idx] = None
                continue
            instr = ex["instruction"].strip()
            prompt = PLAIN_TEMPLATE.format(instruction=instr)
            if prompt in self.seen:
                continue
            ids = self.tok.encode(prompt)
            if not ids or len(ids) > self.cfg.prompt_max_tokens:
                continue
            self.seen.add(prompt)
            return {
                "instruction": instr,
                "prompt": prompt,
                "prompt_ids": list(ids),
                "gold": extract_answer(ex["response"]),
                "category": cat,
                "difficulty": ex.get("difficulty", ""),
            }
        raise RuntimeError(f"could not sample a valid prompt for {cat!r}")

    def sample(self) -> Dict[str, Any]:
        idx = self.rng.choices(range(len(self.entries)), weights=self.weights, k=1)[0]
        return self._next_prompt(idx)


# --------------------------------------------------------------- logprobs
def sequence_completion_logprobs(
    model: LoopMoE, ids: torch.Tensor, prompt_len: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-probabilities of the completion tokens + MoE aux loss.

    ``ids`` is [1, T] int64 where ``ids[0, :prompt_len]`` is the prompt and
    ``ids[0, prompt_len:]`` the completion.  Differentiable w.r.t. ``model``.
    """
    _logits, _ce, aux, _z = model(ids, return_logits=True)
    logits = _logits[0, prompt_len - 1 : -1].float()  # [C, V]: predicts ids[prompt_len:]
    targets = ids[0, prompt_len:]
    tok_lp = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    return tok_lp, aux


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    import contextlib

    return contextlib.nullcontext()


def _routing_snapshot(policy: LoopMoE, prompt_ids: Sequence[Sequence[int]], device: torch.device) -> List[float]:
    policy.reset_routing_stats()
    policy.set_routing_stats(True)
    try:
        with torch.no_grad():
            for ids in prompt_ids:
                if not ids:
                    continue
                x = torch.tensor([ids], dtype=torch.long, device=device)
                policy(x)
        st = policy.routing_stats()["overall"]
        return [float(v) for v in st["gate_share"]]
    finally:
        policy.set_routing_stats(False)


# ------------------------------------------------------------------ training
def grpo_train(
    policy: LoopMoE,
    ref: LoopMoE,
    tokenizer,
    cfg: GRPOConfig,
    steps: int,
    ckpt_dir: str | Path,
    reports_dir: str | Path,
    *,
    device: str = "cuda",
    log_name: str = "grpo_log.jsonl",
    tag: str = "grpo",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run ``steps`` GRPO optimizer steps and write checkpoints + logs."""
    dev = torch.device(device)
    ckpt_dir = Path(ckpt_dir)
    reports_dir = Path(reports_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / log_name

    policy.to(dev)
    ref.to(dev)
    policy.gradient_checkpointing = bool(cfg.grad_checkpoint)
    ref.gradient_checkpointing = False
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    sel = configure_trainable(policy, cfg.expert_indices, cfg.routers)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay)
    pool = PromptPool(tokenizer, cfg)

    t_start = time.time()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    hist: List[Dict[str, Any]] = []
    total_skipped = 0
    total_valid_groups = 0
    total_seqs = 0

    for step in range(1, int(steps) + 1):
        t_step = time.time()
        groups: List[Dict[str, Any]] = []
        skipped = 0
        attempts = 0
        max_attempts = int(cfg.prompts_per_batch) + int(cfg.max_skip_attempts)
        while len(groups) < int(cfg.prompts_per_batch) and attempts < max_attempts:
            attempts += 1
            p = pool.sample()
            g_seed = int(cfg.seed) * 100003 + step * 97 + attempts * 13
            from .eval import generate_texts

            gens = generate_texts(
                policy, tokenizer, [p["prompt"]] * int(cfg.group_size),
                max_new_tokens=int(cfg.max_new_tokens),
                batch_size=int(cfg.group_size),
                temperature=float(cfg.temperature),
                top_k=int(cfg.top_k), top_p=float(cfg.top_p),
                seed=g_seed, max_prompt_tokens=int(cfg.prompt_max_tokens),
            )
            rewards = [reward_for(p["category"], g["text"], p["gold"], bool(g["truncated"])) for g in gens]
            advs = group_advantages(rewards)
            if advs is None:
                skipped += 1
                continue
            seqs = []
            for g, r, a in zip(gens, rewards, advs):
                comp_ids = list(g["ids"])
                if not comp_ids:
                    continue
                total_len = len(p["prompt_ids"]) + len(comp_ids)
                if total_len > policy.cfg.max_seq_len:
                    comp_ids = comp_ids[: policy.cfg.max_seq_len - len(p["prompt_ids"])]
                    if not comp_ids:
                        continue
                seqs.append({
                    "ids": list(p["prompt_ids"]) + comp_ids,
                    "prompt_len": len(p["prompt_ids"]),
                    "advantage": float(a), "reward": float(r),
                    "gen_len": len(comp_ids), "truncated": bool(g["truncated"]),
                })
            if len(seqs) < 2:
                skipped += 1
                continue
            groups.append({"prompt": p, "seqs": seqs, "rewards": rewards})

        total_skipped += skipped
        step_rec: Dict[str, Any] = {
            "step": step, "valid_groups": len(groups), "skipped_groups": skipped,
            "completions": sum(len(g["seqs"]) for g in groups),
        }
        if groups:
            opt.zero_grad(set_to_none=True)
            n_total = sum(len(g["seqs"]) for g in groups)
            loss_sum = 0.0
            kl_sum = 0.0
            mean_reward_sum = 0.0
            pass_groups = 0
            trunc_count = 0
            gen_len_sum = 0
            by_cat: Dict[str, List[float]] = {}
            for g in groups:
                p = g["prompt"]
                cat = p["category"]
                if max(g["rewards"]) > 0:
                    pass_groups += 1
                by_cat.setdefault(cat, [])
                by_cat[cat].append(1.0 if max(g["rewards"]) > 0 else 0.0)
                for sq in g["seqs"]:
                    ids = torch.tensor([sq["ids"]], dtype=torch.long, device=dev)
                    plen = int(sq["prompt_len"])
                    # reference log-probs (frozen)
                    with torch.no_grad():
                        with _autocast(dev, cfg.use_autocast):
                            ref_lp, _ = sequence_completion_logprobs(ref, ids, plen)
                    # policy log-probs + backward (one sequence at a time for VRAM)
                    policy.train()
                    with _autocast(dev, cfg.use_autocast):
                        pol_lp, aux = sequence_completion_logprobs(policy, ids, plen)
                    with torch.no_grad():
                        ratio = (pol_lp.detach() - ref_lp)
                        kl = (ratio.exp() - ratio - 1.0).mean()
                    seq_loss = -(float(sq["advantage"]) * pol_lp.mean()) + float(cfg.kl_beta) * kl
                    seq_loss = seq_loss + float(cfg.aux_coef) * aux
                    (seq_loss / float(n_total)).backward()
                    loss_sum += float(seq_loss.detach())
                    kl_sum += float(kl)
                    mean_reward_sum += float(sq["reward"])
                    trunc_count += int(sq["truncated"])
                    gen_len_sum += int(sq["gen_len"])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(cfg.grad_clip)))
            opt.step()
            total_valid_groups += len(groups)
            total_seqs += n_total
            step_rec.update({
                "mean_reward": round(mean_reward_sum / max(1, n_total), 4),
                "pass_at_g": round(pass_groups / max(1, len(groups)), 4),
                "truncated": int(trunc_count),
                "mean_gen_len": round(gen_len_sum / max(1, n_total), 1),
                "loss": round(loss_sum / max(1, n_total), 4),
                "kl": round(kl_sum / max(1, n_total), 5),
                "grad_norm": round(grad_norm, 4),
                "by_category_pass": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_cat.items())},
            })
            if cfg.routing_every and step % int(cfg.routing_every) == 0:
                step_rec["gate_share"] = [
                    round(v, 4) for v in _routing_snapshot(policy, [g["prompt"]["prompt_ids"] for g in groups], dev)
                ]
        step_rec["elapsed_s"] = round(time.time() - t_step, 1)
        if dev.type == "cuda":
            step_rec["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            step_rec["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        hist.append(step_rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(step_rec) + "\n")
        if verbose:
            msg = (f"[grpo {tag}] step {step}/{steps} groups={step_rec['valid_groups']} "
                   f"skip={skipped} pass@G={step_rec.get('pass_at_g', 0):.2f} "
                   f"reward={step_rec.get('mean_reward', 0):.3f} kl={step_rec.get('kl', 0):.4f} "
                   f"gn={step_rec.get('grad_norm', 0):.2f} {step_rec['elapsed_s']}s")
            if "peak_alloc_mib" in step_rec:
                msg += f" vram={step_rec['peak_reserved_mib']:.0f}MiB"
            print(msg, flush=True)

        if cfg.ckpt_every and step % int(cfg.ckpt_every) == 0:
            sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            save_warm_start_checkpoint(
                str(ckpt_dir / f"step_{step:04d}.pt"), policy.cfg, sd,
                meta={"operation": "grpo", "tag": tag, "step": step},
            )
            save_warm_start_checkpoint(
                str(ckpt_dir / "latest.pt"), policy.cfg, sd,
                meta={"operation": "grpo", "tag": tag, "step": step},
            )

    elapsed = time.time() - t_start
    summary = {
        "tag": tag,
        "init": None,
        "selection": sel,
        "config": cfg.to_dict(),
        "steps": int(steps),
        "elapsed_s": round(elapsed, 1),
        "total_valid_groups": total_valid_groups,
        "total_seqs": total_seqs,
        "total_skipped_groups": total_skipped,
        "history": hist,
    }
    if dev.type == "cuda":
        summary["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        summary["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    out = reports_dir / f"grpo_{tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
