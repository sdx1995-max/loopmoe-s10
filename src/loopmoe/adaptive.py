"""Self-improvement loops used during pretraining.

Two adaptive mechanisms shape the data mixture on the fly, both driven only by
measurements on the model itself:

``AdaptiveCurriculum``
    Every ``probe_every_tokens`` the model is probed on a fixed synthetic bank
    (5 data domains x easy/medium/hard buckets).  Greedy answers are matched
    exactly against the generator's reference answer.  For each (domain,
    bucket) the accuracy ``acc`` maps to a target weight through a Gaussian
    centred at ``target_acc`` (0.65) plus a small bonus; a bucket solved above
    ``promote_acc`` for ``promote_after`` consecutive probes is further halved
    (promotion).  Target weights are blended into the previous bucket weights
    with EMA ``ema``, clamped to ``[floor, cap]`` and renormalised.

``AdaptiveMixture``
    Every ``mixture_update_tokens`` the per-domain training loss EMA is
    compared to the mean across domains.  Domains whose loss is above average
    get a multiplicatively larger target weight (``ratio ** strength``); the
    target is EMA-blended with the current weights, clamped to at most a
    +/-``max_step`` relative move per update, then projected onto
    ``[floor, ceiling]`` with the simplex constraint.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .plan import DIFFICULTY_BUCKETS, PRETRAIN_DOMAINS, SYNTH_GEN_DOMAIN
from .synthetic import registry

# Synthetic categories whose responses have exact verifiable answers, used for
# probing accuracy per difficulty bucket.  Free-form categories are excluded.
PROBE_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "english": ("story_qa",),
    "code": ("code_output",),
    "math": tuple(registry.CATEGORIES_BY_DOMAIN["math"]),
    "logic": tuple(registry.CATEGORIES_BY_DOMAIN["logic"]),
    "instruct": (
        "instruct_case",
        "instruct_count",
        "instruct_transform",
        "instruct_sentiment",
        "instruct_grammar",
        "instruct_sort",
    ),
}

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
_ANSWER_RE = re.compile(r"(?:####|Answer:)[ \t]*([^\n]+)")


# ------------------------------------------------------------ answer matching
def normalize_answer(text: str) -> str:
    """Lowercase / whitespace-normalise / strip edge punctuation of an answer."""
    s = (text or "").strip().lower()
    s = s.strip(" \"'`")
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".,;:")
    return s.strip()


def extract_answer(text: str) -> str:
    """Extract the final answer from a response (or a model completion).

    Recognises the generators' final markers (``#### <answer>`` and
    ``Answer: <answer>``).  Falls back to the last non-empty line.
    """
    text = text or ""
    matches = list(_ANSWER_RE.finditer(text))
    if matches:
        raw = matches[-1].group(1)
    else:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        raw = lines[-1] if lines else ""
    return normalize_answer(raw)


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


# ---------------------------------------------------------------- probe bank
@dataclass
class ProbeTask:
    domain: str
    bucket: str
    category: str
    prompt: str
    prompt_ids: List[int]
    answer: str


def build_probe_bank(
    tokenizer,
    domains: Optional[Iterable[str]] = None,
    buckets: Sequence[str] = DIFFICULTY_BUCKETS,
    tasks_per_bucket: int = 24,
    max_prompt_tokens: int = 180,
    seed: int = 20261026,
    max_candidates_factor: int = 40,
) -> Dict[str, Dict[str, List[ProbeTask]]]:
    """Deterministically build fixed probe tasks per (domain, bucket).

    Tasks are generated from the synthetic registry (never from training
    shards), encoded once, and kept only if ``len(prompt_ids) <=
    max_prompt_tokens`` so they work from the earliest sequence length.
    """
    domain_list = list(domains) if domains is not None else list(PRETRAIN_DOMAINS)
    bank: Dict[str, Dict[str, List[ProbeTask]]] = {}
    for domain in domain_list:
        if domain not in PROBE_CATEGORIES:
            raise KeyError(f"no probe categories for domain {domain!r}")
        cats = PROBE_CATEGORIES[domain]
        cat_weights = {c: 1.0 for c in cats}
        bank[domain] = {}
        for bucket in buckets:
            bucket_seed = (
                seed * 1009
                + sum(ord(ch) * (i + 1) for i, ch in enumerate(domain)) * 31
                + buckets.index(bucket) * 7
            ) % (2**31 - 1)
            tasks: List[ProbeTask] = []
            max_candidates = max(tasks_per_bucket * max_candidates_factor, 200)
            seen_prompts = set()
            for ex in registry.iter_examples(
                cat_weights,
                count=max_candidates,
                seed=bucket_seed,
                difficulties=[bucket],
            ):
                prompt = PROMPT_TEMPLATE.format(instruction=ex["instruction"].strip())
                ids = tokenizer.encode(prompt)
                if len(ids) > max_prompt_tokens or not ids:
                    continue
                if prompt in seen_prompts:
                    continue
                seen_prompts.add(prompt)
                tasks.append(
                    ProbeTask(
                        domain=domain,
                        bucket=bucket,
                        category=ex.get("category", ""),
                        prompt=prompt,
                        prompt_ids=list(ids),
                        answer=extract_answer(ex["response"]),
                    )
                )
                if len(tasks) >= tasks_per_bucket:
                    break
            if len(tasks) < tasks_per_bucket:
                raise ValueError(
                    f"could only build {len(tasks)} probe tasks for {domain}/{bucket} "
                    f"within {max_prompt_tokens} prompt tokens (wanted {tasks_per_bucket})"
                )
            bank[domain][bucket] = tasks
    return bank


def probe_domain(
    model,
    tokenizer,
    domain_bank: Dict[str, List[ProbeTask]],
    max_prompt_tokens: int,
    max_new_tokens: int = 64,
    batch_size: int = 24,
    pad_id: Optional[int] = None,
    eos_id: Optional[int] = None,
    buckets: Optional[Sequence[str]] = None,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Run greedy probing over one domain's buckets; returns per-bucket accuracy."""
    device = next(model.parameters()).device
    if pad_id is None:
        pad_id = getattr(tokenizer, "pad_id", None)
        pad_id = int(pad_id) if pad_id is not None else 0
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_id", None)
        eos_id = int(eos_id) if eos_id is not None else None
    bucket_names = list(buckets) if buckets is not None else list(domain_bank)
    stats: Dict[str, Dict[str, Any]] = {
        b: {"correct": 0, "total": 0, "acc": 0.0} for b in bucket_names
    }
    predictions: List[Dict[str, Any]] = []
    was_training = model.training
    model.eval()
    try:
        for bucket in bucket_names:
            tasks = [
                t for t in domain_bank.get(bucket, []) if len(t.prompt_ids) <= max_prompt_tokens
            ]
            if not tasks:
                continue
            for start in range(0, len(tasks), batch_size):
                chunk = tasks[start : start + batch_size]
                max_len = max(len(t.prompt_ids) for t in chunk)
                if max_len + max_new_tokens > model.cfg.max_seq_len:
                    raise ValueError(
                        f"probe prompt length {max_len} + {max_new_tokens} exceeds max_seq_len "
                        f"{model.cfg.max_seq_len}"
                    )
                ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
                mask = torch.zeros((len(chunk), max_len), dtype=torch.bool)
                for i, task in enumerate(chunk):
                    n = len(task.prompt_ids)
                    ids[i, max_len - n :] = torch.tensor(task.prompt_ids, dtype=torch.long)
                    mask[i, max_len - n :] = True
                out_ids, out_mask = model.generate_batch(
                    ids.to(device),
                    attention_mask=mask.to(device),
                    max_new_tokens=max_new_tokens,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    temperature=0.0,
                )
                rows = out_ids.cpu().tolist()
                rows_mask = out_mask.cpu().tolist()
                for task, row, mrow in zip(chunk, rows, rows_mask):
                    gen: List[int] = []
                    for tid, valid in zip(row, mrow):
                        if not valid:
                            break
                        if eos_id is not None and int(tid) == eos_id:
                            break
                        gen.append(int(tid))
                    text = tokenizer.decode(gen)
                    pred = extract_answer(text)
                    ok = exact_match(pred, task.answer)
                    stats[bucket]["total"] += 1
                    stats[bucket]["correct"] += int(ok)
                    if return_predictions:
                        predictions.append(
                            {
                                "bucket": bucket,
                                "category": task.category,
                                "pred": pred,
                                "gold": task.answer,
                                "correct": ok,
                                "text": text,
                            }
                        )
    finally:
        model.train(was_training)
    for b in bucket_names:
        total = stats[b]["total"]
        stats[b]["acc"] = (stats[b]["correct"] / total) if total else 0.0
    out: Dict[str, Any] = dict(stats)
    if return_predictions:
        out["predictions"] = predictions
    return out


# ----------------------------------------------------------- simplex helper
def clamp_normalize(weights: Dict[str, float], floor: float, cap: float) -> Dict[str, float]:
    """Project ``weights`` onto {w: sum=1, floor<=w_i<=cap} (Euclidean / shift)."""
    keys = list(weights)
    n = len(keys)
    if n == 0:
        return {}
    floor = max(0.0, float(floor))
    cap = min(1.0, float(cap))
    if floor * n > 1.0:
        floor = 1.0 / n
    if cap * n < 1.0:
        cap = 1.0 / n
    if floor > cap:
        floor = cap = 1.0 / n
    vals: Dict[str, float] = {}
    for k in keys:
        v = float(weights.get(k, 0.0))
        vals[k] = v if math.isfinite(v) and v > 0 else 0.0
    total = sum(vals.values())
    if total <= 0:
        vals = {k: 1.0 / n for k in keys}
    else:
        vals = {k: v / total for k, v in vals.items()}
    if abs(floor - cap) < 1e-15:
        return {k: floor for k in keys}
    lo, hi = -2.0, 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = sum(min(cap, max(floor, v + mid)) for v in vals.values())
        if s > 1.0:
            hi = mid
        else:
            lo = mid
    lam = 0.5 * (lo + hi)
    out = {k: min(cap, max(floor, v + lam)) for k, v in vals.items()}
    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


# ---------------------------------------------------------- adaptive weights
class AdaptiveMixture:
    """Domain mixture adapted from per-domain training loss relative to mean."""

    def __init__(
        self,
        domains: Sequence[str] = PRETRAIN_DOMAINS,
        initial_weights: Optional[Dict[str, float]] = None,
        loss_ema_decay: float = 0.5,
        strength: float = 0.6,
        weight_ema: float = 0.5,
        max_step: float = 0.20,
        floor: float = 0.05,
        ceiling: float = 0.50,
    ) -> None:
        self.domains = list(domains)
        if not self.domains:
            raise ValueError("AdaptiveMixture needs at least one domain")
        init = initial_weights or {d: 1.0 / len(self.domains) for d in self.domains}
        vals = {d: max(0.0, float(init.get(d, 0.0))) for d in self.domains}
        if sum(vals.values()) <= 0:
            vals = {d: 1.0 / len(self.domains) for d in self.domains}
        self.floor = float(floor)
        self.ceiling = float(ceiling)
        self.weights = clamp_normalize(vals, self.floor, self.ceiling)
        self.loss_ema_decay = float(loss_ema_decay)
        self.strength = float(strength)
        self.weight_ema = float(weight_ema)
        self.max_step = float(max_step)
        self.loss_ema: Dict[str, Optional[float]] = {d: None for d in self.domains}
        self.updates = 0

    def update(self, mean_losses: Dict[str, Optional[float]]) -> Dict[str, Any]:
        """Feed per-domain mean losses of the last window and adapt weights."""
        old = dict(self.weights)
        for d in self.domains:
            v = mean_losses.get(d)
            if v is None:
                continue
            v = float(v)
            if not math.isfinite(v):
                continue
            prev = self.loss_ema[d]
            if prev is None:
                self.loss_ema[d] = v
            else:
                self.loss_ema[d] = self.loss_ema_decay * prev + (1.0 - self.loss_ema_decay) * v
        entries = {
            "weights_before": old,
            "loss_ema": {d: self.loss_ema[d] for d in self.domains},
            "updated": False,
        }
        if any(self.loss_ema[d] is None for d in self.domains):
            entries["weights_after"] = dict(old)
            return entries
        vals = [float(self.loss_ema[d]) for d in self.domains]
        mean = sum(vals) / len(vals)
        if mean <= 0:
            entries["weights_after"] = dict(old)
            return entries
        ratios: Dict[str, float] = {}
        raw: Dict[str, float] = {}
        for d in self.domains:
            r = float(self.loss_ema[d]) / mean
            r = min(2.0, max(0.5, r))
            ratios[d] = r
            raw[d] = max(1e-12, old[d]) * (r ** self.strength)
        tot = sum(raw.values())
        target = {d: raw[d] / tot for d in self.domains}
        blended = {
            d: (1.0 - self.weight_ema) * old[d] + self.weight_ema * target[d]
            for d in self.domains
        }
        stepped = {
            d: min((1.0 + self.max_step) * old[d], max((1.0 - self.max_step) * old[d], blended[d]))
            for d in self.domains
        }
        new = clamp_normalize(stepped, self.floor, self.ceiling)
        self.weights = new
        self.updates += 1
        entries.update(
            {
                "weights_after": dict(new),
                "mean_loss": mean,
                "ratios": ratios,
                "target": target,
                "updated": True,
            }
        )
        return entries

    def state_dict(self) -> dict:
        return {
            "domains": list(self.domains),
            "weights": dict(self.weights),
            "loss_ema": dict(self.loss_ema),
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict) -> None:
        if "weights" in state:
            self.weights = clamp_normalize(state["weights"], self.floor, self.ceiling)
        if "loss_ema" in state:
            self.loss_ema = {d: state["loss_ema"].get(d) for d in self.domains}
        self.updates = int(state.get("updates", self.updates))


class AdaptiveCurriculum:
    """Per-domain difficulty-bucket weights adapted from probe accuracy."""

    def __init__(
        self,
        domains: Sequence[str] = PRETRAIN_DOMAINS,
        buckets: Sequence[str] = DIFFICULTY_BUCKETS,
        ema: float = 0.5,
        target_acc: float = 0.65,
        width: float = 0.28,
        bonus: float = 0.05,
        floor: float = 0.05,
        cap: float = 0.80,
        promote_acc: float = 0.85,
        promote_after: int = 2,
    ) -> None:
        self.domains = list(domains)
        self.buckets = tuple(buckets)
        self.ema = float(ema)
        self.target_acc = float(target_acc)
        self.width = float(width)
        self.bonus = float(bonus)
        self.floor = float(floor)
        self.cap = float(cap)
        self.promote_acc = float(promote_acc)
        self.promote_after = int(promote_after)
        self.weights: Dict[str, Dict[str, float]] = {
            d: {b: 1.0 / len(self.buckets) for b in self.buckets} for d in self.domains
        }
        self.streaks: Dict[str, Dict[str, int]] = {
            d: {b: 0 for b in self.buckets} for d in self.domains
        }
        self.probe_counts: Dict[str, int] = {d: 0 for d in self.domains}

    def score(self, acc: float) -> float:
        z = (float(acc) - self.target_acc) / self.width
        return math.exp(-(z * z)) + self.bonus

    def bucket_weights(self, domain: str) -> Dict[str, float]:
        return dict(self.weights[domain])

    def update_domain(self, domain: str, accuracies: Dict[str, float]) -> Dict[str, Any]:
        """Update one domain's bucket weights from measured accuracies."""
        if domain not in self.weights:
            raise KeyError(f"unknown curriculum domain {domain!r}")
        old = dict(self.weights[domain])
        scores: Dict[str, float] = {}
        promoted: Dict[str, bool] = {}
        for b in self.buckets:
            acc = float(accuracies.get(b, 0.0))
            if acc > self.promote_acc:
                self.streaks[domain][b] += 1
            else:
                self.streaks[domain][b] = 0
            promoted[b] = self.streaks[domain][b] >= self.promote_after
            s = self.score(acc)
            if promoted[b]:
                s *= 0.5
            scores[b] = s
        total = sum(scores.values())
        if total <= 0:
            target = {b: 1.0 / len(self.buckets) for b in self.buckets}
        else:
            target = {b: scores[b] / total for b in self.buckets}
        blended = {
            b: (1.0 - self.ema) * old[b] + self.ema * target[b] for b in self.buckets
        }
        new = clamp_normalize(blended, self.floor, self.cap)
        self.weights[domain] = new
        self.probe_counts[domain] += 1
        return {
            "weights_before": old,
            "weights_after": dict(new),
            "scores": scores,
            "target": target,
            "promoted": promoted,
            "streaks": dict(self.streaks[domain]),
            "accuracies": {b: float(accuracies.get(b, 0.0)) for b in self.buckets},
        }

    def state_dict(self) -> dict:
        return {
            "domains": list(self.domains),
            "buckets": list(self.buckets),
            "weights": {d: dict(w) for d, w in self.weights.items()},
            "streaks": {d: dict(s) for d, s in self.streaks.items()},
            "probe_counts": dict(self.probe_counts),
        }

    def load_state_dict(self, state: dict) -> None:
        for d in self.domains:
            if d in state.get("weights", {}):
                self.weights[d] = clamp_normalize(state["weights"][d], self.floor, self.cap)
            if d in state.get("streaks", {}):
                self.streaks[d] = {b: int(state["streaks"][d].get(b, 0)) for b in self.buckets}
        for d, n in state.get("probe_counts", {}).items():
            if d in self.probe_counts:
                self.probe_counts[d] = int(n)
