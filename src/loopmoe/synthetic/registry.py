"""Registry that ties all synthetic generators together."""

from __future__ import annotations

import random
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from . import code_gen, instruct_gen, logic_gen, math_gen, story_gen

MODULES = {
    "math": math_gen,
    "logic": logic_gen,
    "code": code_gen,
    "story": story_gen,
    "instruct": instruct_gen,
}
DIFFICULTIES = ("easy", "medium", "hard")

CATEGORY_MODULE: Dict[str, object] = {}
for _domain, _mod in MODULES.items():
    for _cat in _mod.CATEGORIES:
        CATEGORY_MODULE[_cat] = _mod

ALL_CATEGORIES: List[str] = sorted(CATEGORY_MODULE)
CATEGORIES_BY_DOMAIN: Dict[str, List[str]] = {
    domain: list(mod.CATEGORIES) for domain, mod in MODULES.items()
}


def generate(category: str, difficulty: str, rng: Optional[random.Random] = None, seed: Optional[int] = None) -> Dict[str, str]:
    if category not in CATEGORY_MODULE:
        raise ValueError(f"unknown synthetic category {category!r}")
    if rng is None:
        rng = random.Random(seed if seed is not None else 0)
    mod = CATEGORY_MODULE[category]
    out = mod.generate(category, difficulty, rng)  # type: ignore[attr-defined]
    out["domain"] = category.split("_", 1)[0]
    return out


def format_sft(example: Dict[str, str]) -> str:
    """Canonical instruction format used for SFT and synthetic pretraining text."""
    return (
        "### Instruction:\n"
        + example["instruction"].strip()
        + "\n\n### Response:\n"
        + example["response"].strip()
    )


def iter_examples(
    category_weights: Dict[str, float],
    count: int,
    seed: int = 0,
    difficulties: Iterable[str] = DIFFICULTIES,
    domain_prefix: bool = True,
) -> Iterator[Dict[str, str]]:
    """Yield ``count`` synthetic examples sampled by category weights.

    Keys in ``category_weights`` may be full categories (``math_add``) or
    domains (``math``) when ``domain_prefix`` is true.  Weights need not sum
    to one.
    """
    rng = random.Random(seed)
    expanded: Dict[str, float] = {}
    for key, w in category_weights.items():
        if w <= 0:
            continue
        if key in CATEGORY_MODULE:
            expanded[key] = expanded.get(key, 0.0) + float(w)
        elif domain_prefix and key in CATEGORIES_BY_DOMAIN:
            cats = CATEGORIES_BY_DOMAIN[key]
            for c in cats:
                expanded[c] = expanded.get(c, 0.0) + float(w) / len(cats)
        else:
            raise ValueError(f"unknown category/domain {key!r}")
    if not expanded:
        return
    cats = sorted(expanded)
    weights = [expanded[c] for c in cats]
    diff_list = list(difficulties)
    for i in range(count):
        cat = rng.choices(cats, weights=weights, k=1)[0]
        diff = diff_list[(i + rng.randrange(len(diff_list))) % len(diff_list)]
        ex = generate(cat, diff, rng)
        ex["id"] = f"{cat}-{diff}-{seed}-{i}"
        yield ex
