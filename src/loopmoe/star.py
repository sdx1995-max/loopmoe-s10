"""STaR-style self-training: rejection sampling of reasoning traces + retraining.

Round ``r`` of STaR:

1. build a fresh bank of trainable problems (synthetic math / logic / code
   output / story QA / checkable instruct tasks + GSM8K train problems);
2. sample ``config.samples`` completions per problem from the current model at
   temperature ``config.temperature``;
3. keep completions whose extracted final answer matches the reference
   (greedy-verified exact match) as new SFT examples;
4. optionally fill prompts that produced no correct sample with a gold trace
   ("hint", capped by ``config.hint_frac``) so the round still covers them;
5. mix accepted traces with a replay subset of the original SFT set and
   retrain (see :mod:`loopmoe.sft` and ``scripts/run_star.py``).

Everything is deterministic given the seeds and runs against the same
from-scratch Looped MoE model.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .adaptive import exact_match, extract_answer
from .eval import generate_texts

_ROOT = Path(__file__).resolve().parents[2]

STAR_DOMAIN_CATEGORIES: Dict[str, Dict[str, float]] = {
    "math": {
        "math_add": 1.0, "math_sub": 1.0, "math_mul": 1.0,
        "math_div": 1.0, "math_word": 1.0, "math_expr": 1.0,
    },
    "logic": {
        "logic_truth": 1.0, "logic_bool": 1.0, "logic_order": 1.0,
        "logic_syllogism": 1.0, "logic_knights": 1.0, "logic_sequence": 1.0,
        "logic_prime": 1.0, "logic_mod": 1.0, "logic_gcd": 1.0,
    },
    "code": {"code_output": 1.0},
    "story": {"story_qa": 1.0},
    "instruct": {
        "instruct_count": 1.0, "instruct_sentiment": 1.0,
        "instruct_transform": 1.0, "instruct_grammar": 1.0,
    },
}
STAR_DOMAINS: Tuple[str, ...] = ("math", "logic", "code", "story", "instruct")


@dataclass
class RejectionConfig:
    samples: int = 6
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    max_new_tokens: int = 160
    max_prompt_tokens: int = 240
    batch_size: int = 24
    max_per_prompt: int = 2
    hint_frac: float = 0.15
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------- prompt bank
def build_star_prompts(
    tokenizer,
    counts: Dict[str, int],
    gsm8k_count: int = 0,
    gsm8k_path: str | Path = _ROOT / "downloads" / "gsm8k" / "train.parquet",
    max_prompt_tokens: int = 240,
    seed: int = 0,
    difficulties: Sequence[str] = ("easy", "medium", "hard"),
) -> List[Dict[str, Any]]:
    """Build the problem bank for one STaR round (fresh seed each round)."""
    from .sft import PLAIN_TEMPLATE, examples_from_gsm8k_pairs, load_gsm8k_pairs
    from .synthetic import registry

    rng = random.Random(seed + 991)
    prompts: List[Dict[str, Any]] = []
    seen = set()
    for i, domain in enumerate(STAR_DOMAINS):
        n = int(counts.get(domain, 0))
        if n <= 0:
            continue
        weights = STAR_DOMAIN_CATEGORIES[domain]
        got = 0
        attempts = 0
        while got < n and attempts < n * 4 + 50:
            attempts += 1
            batch_n = min(n - got + 16, max(32, n // 4))
            for ex in registry.iter_examples(
                weights, count=batch_n, seed=seed + 1000 * (i + 1) + attempts * 17,
                difficulties=list(difficulties),
            ):
                instr = ex["instruction"].strip()
                prompt = PLAIN_TEMPLATE.format(instruction=instr)
                if prompt in seen:
                    continue
                ids = tokenizer.encode(prompt)
                if not ids or len(ids) > max_prompt_tokens:
                    continue
                seen.add(prompt)
                prompts.append(
                    {
                        "instruction": instr,
                        "prompt_kind": "plain",
                        "context": "",
                        "gold": extract_answer(ex["response"]),
                        "gold_response": ex["response"].strip(),
                        "category": ex.get("category", ""),
                        "domain": domain,
                        "source": "star_bank",
                        "prompt": prompt,
                        "prompt_ids": len(ids),
                    }
                )
                got += 1
                if got >= n:
                    break

    if gsm8k_count > 0 and Path(gsm8k_path).exists():
        pairs = load_gsm8k_pairs(gsm8k_path)
        exs = examples_from_gsm8k_pairs(pairs)
        rng.shuffle(exs)
        g = 0
        for ex in exs:
            if g >= gsm8k_count:
                break
            instr = ex["instruction"].strip()
            prompt = PLAIN_TEMPLATE.format(instruction=instr)
            if prompt in seen:
                continue
            ids = tokenizer.encode(prompt)
            if not ids or len(ids) > max_prompt_tokens:
                continue
            seen.add(prompt)
            prompts.append(
                {
                    "instruction": instr,
                    "prompt_kind": "plain",
                    "context": "",
                    "gold": extract_answer(ex["response"]),
                    "gold_response": ex["response"].strip(),
                    "category": "gsm8k",
                    "domain": "math",
                    "source": "star_gsm8k",
                    "prompt": prompt,
                    "prompt_ids": len(ids),
                }
            )
            g += 1
    rng.shuffle(prompts)
    return prompts


def build_star_category_prompts(
    tokenizer,
    category_counts: Dict[str, int],
    max_prompt_tokens: int = 240,
    seed: int = 0,
    difficulties: Sequence[str] = ("easy", "medium", "hard"),
) -> List[Dict[str, Any]]:
    """Build a STaR prompt bank restricted to explicit synthetic categories.

    ``category_counts`` maps full category names (e.g. ``logic_truth``,
    ``logic_knights``, ``code_output``) to prompt counts.  Same prompt format,
    gold extraction and dedupe as :func:`build_star_prompts`, but only the
    requested categories are sampled (for targeted fine-tuning rounds).
    """
    from .sft import PLAIN_TEMPLATE
    from .synthetic import registry

    unknown = [c for c in category_counts if c not in registry.CATEGORY_MODULE]
    if unknown:
        raise ValueError(f"unknown synthetic category {unknown}; known: {registry.ALL_CATEGORIES}")
    prompts: List[Dict[str, Any]] = []
    seen = set()
    for i, (cat, n_raw) in enumerate(sorted(category_counts.items())):
        n = int(n_raw)
        if n <= 0:
            continue
        domain = cat.split("_", 1)[0]
        got = 0
        attempts = 0
        while got < n and attempts < n * 4 + 50:
            attempts += 1
            batch_n = min(n - got + 16, max(32, n // 4))
            for ex in registry.iter_examples(
                {cat: 1.0}, count=batch_n, seed=seed + 1000 * (i + 1) + attempts * 17,
                difficulties=list(difficulties),
            ):
                instr = ex["instruction"].strip()
                prompt = PLAIN_TEMPLATE.format(instruction=instr)
                if prompt in seen:
                    continue
                ids = tokenizer.encode(prompt)
                if not ids or len(ids) > max_prompt_tokens:
                    continue
                seen.add(prompt)
                prompts.append(
                    {
                        "instruction": instr,
                        "prompt_kind": "plain",
                        "context": "",
                        "gold": extract_answer(ex["response"]),
                        "gold_response": ex["response"].strip(),
                        "category": ex.get("category", cat),
                        "domain": domain,
                        "source": "star_bank",
                        "prompt": prompt,
                        "prompt_ids": len(ids),
                    }
                )
                got += 1
                if got >= n:
                    break
    random.Random(seed + 991).shuffle(prompts)
    return prompts


# --------------------------------------------------------- rejection sampling
def rejection_sample(
    model,
    tokenizer,
    prompts: Sequence[Dict[str, Any]],
    cfg: RejectionConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sample traces per prompt and keep those whose final answer matches."""
    t0 = time.time()
    k = max(1, int(cfg.samples))
    expanded: List[str] = []
    for p in prompts:
        expanded.extend([p["prompt"]] * k)
    gens = generate_texts(
        model, tokenizer, expanded,
        max_new_tokens=cfg.max_new_tokens,
        batch_size=cfg.batch_size,
        temperature=cfg.temperature,
        top_k=cfg.top_k,
        top_p=cfg.top_p,
        seed=cfg.seed,
        max_prompt_tokens=cfg.max_prompt_tokens,
    )
    rng = random.Random(cfg.seed + 13)
    accepted: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "prompts": len(prompts),
        "samples_per_prompt": k,
        "completions": len(gens),
        "accepted": 0,
        "accepted_prompts": 0,
        "hint_prompts": 0,
        "no_correct_prompts": 0,
        "empty_prompts": 0,
        "by_category": {},
        "by_domain": {},
    }

    def _bucket(name: str, key: str) -> Dict[str, Any]:
        return stats[name].setdefault(key, {"prompts": 0, "solved_prompts": 0, "accepted": 0, "hints": 0})

    for j, p in enumerate(prompts):
        samples = gens[j * k : (j + 1) * k]
        cat, dom = p["category"], p["domain"]
        cb, db = _bucket("by_category", cat), _bucket("by_domain", dom)
        cb["prompts"] += 1
        db["prompts"] += 1
        good: List[str] = []
        n_empty = 0
        for g in samples:
            text = g["text"]
            if not text.strip():
                n_empty += 1
                continue
            pred = extract_answer(text)
            if exact_match(pred, p["gold"]):
                good.append(text.strip())
        if n_empty == k:
            stats["empty_prompts"] += 1
        if good:
            stats["accepted_prompts"] += 1
            cb["solved_prompts"] += 1
            db["solved_prompts"] += 1
            # dedupe identical traces, keep up to max_per_prompt
            uniq: List[str] = []
            for t in good:
                if t not in uniq:
                    uniq.append(t)
            for t in uniq[: max(1, int(cfg.max_per_prompt))]:
                accepted.append(
                    {
                        "instruction": p["instruction"],
                        "prompt_kind": p["prompt_kind"],
                        "context": p["context"],
                        "response": t,
                        "category": p["category"],
                        "domain": p["domain"],
                        "source": "star",
                    }
                )
                stats["accepted"] += 1
                cb["accepted"] += 1
                db["accepted"] += 1
        else:
            stats["no_correct_prompts"] += 1
            if cfg.hint_frac > 0 and rng.random() < cfg.hint_frac:
                accepted.append(
                    {
                        "instruction": p["instruction"],
                        "prompt_kind": p["prompt_kind"],
                        "context": p["context"],
                        "response": p["gold_response"],
                        "category": p["category"],
                        "domain": p["domain"],
                        "source": "star_hint",
                    }
                )
                stats["hint_prompts"] += 1
                cb["hints"] += 1
                db["hints"] += 1
    for name in ("by_category", "by_domain"):
        for key, v in stats[name].items():
            v["solve_rate"] = v["solved_prompts"] / v["prompts"] if v["prompts"] else 0.0
    stats["solve_rate"] = stats["accepted_prompts"] / max(1, stats["prompts"])
    stats["elapsed_s"] = round(time.time() - t0, 2)
    return accepted, stats


# ------------------------------------------------------------ mix with replay
def merge_star_with_replay(
    star_examples: Sequence[Dict[str, Any]],
    base_path: str | Path,
    out_path: str | Path,
    replay_frac: float = 0.35,
    star_repeat: int = 2,
    seed: int = 0,
    replay_exclude_categories: Sequence[str] = (),
) -> Dict[str, Any]:
    """Write ``out_path`` = star ex. x repeat + replay sample of original SFT."""
    rng = random.Random(seed + 4242)
    base_all: List[Dict[str, Any]] = []
    with open(base_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            if ex.get("category") in replay_exclude_categories:
                continue
            base_all.append(ex)
    n_replay = int(round(len(base_all) * max(0.0, float(replay_frac))))
    rng.shuffle(base_all)
    replay = base_all[:n_replay]
    merged: List[Dict[str, Any]] = []
    for r in range(max(1, int(star_repeat))):
        for ex in star_examples:
            e = dict(ex)
            e["star_repeat"] = r
            merged.append(e)
    for ex in replay:
        merged.append(ex)
    rng.shuffle(merged)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for ex in merged:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return {
        "out": str(out),
        "total": len(merged),
        "star": len(star_examples) * max(1, int(star_repeat)),
        "star_raw": len(star_examples),
        "star_repeat": max(1, int(star_repeat)),
        "replay": len(replay),
        "base_available": len(base_all),
        "replay_frac": replay_frac,
    }
