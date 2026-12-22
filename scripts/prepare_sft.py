"""Build the raw instruction-tuning (SFT) dataset as JSONL.

Sources (all local):
* synthetic generators across math, logic, code (C/C++), story and instruct;
* GSM8K train (optionally repeated; reasoning with ``#### n`` answers);
* paired tool-call / post-observation traces for CALC, word_count,
  unit_convert, date and lookup, plus direct answers under the tools prompt;
* a small single-turn slice of SmolTalk for open-ended chat.

Output default: ``data/sft/train.jsonl`` (one JSON object per line).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe import sft  # noqa: E402
from loopmoe.synthetic import registry  # noqa: E402

DOMAIN_WEIGHTS = {
    "math": {c: 1.0 for c in registry.CATEGORIES_BY_DOMAIN["math"]},
    "logic": {c: 1.0 for c in registry.CATEGORIES_BY_DOMAIN["logic"]},
    "code": {"code_output": 0.5, "code_write": 0.2, "code_fix": 0.2, "code_concept": 0.1},
    "story": {"story_qa": 0.6, "story_write": 0.4},
    "instruct": {c: 1.0 for c in registry.CATEGORIES_BY_DOMAIN["instruct"]},
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "train.jsonl"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all synthetic/tool/chat counts")
    ap.add_argument("--math", type=int, default=10000)
    ap.add_argument("--logic", type=int, default=8000)
    ap.add_argument("--code", type=int, default=6000)
    ap.add_argument("--story", type=int, default=4000)
    ap.add_argument("--instruct", type=int, default=8000)
    ap.add_argument("--tool-scenarios", type=int, default=4000)
    ap.add_argument("--tool-direct", type=int, default=1500)
    ap.add_argument("--gsm8k", default=str(ROOT / "downloads" / "gsm8k" / "train.parquet"))
    ap.add_argument("--gsm8k-repeats", type=int, default=2)
    ap.add_argument("--smoltalk", type=int, default=2500)
    ap.add_argument("--no-smoltalk", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    scale = float(args.scale)
    examples: List[Dict[str, Any]] = []
    counts: Counter = Counter()

    # ------------------------------------------------ synthetic task domains
    domain_counts = {
        "math": args.math,
        "logic": args.logic,
        "code": args.code,
        "story": args.story,
        "instruct": args.instruct,
    }
    for i, (domain, n) in enumerate(domain_counts.items()):
        n = int(round(n * scale))
        if n <= 0:
            continue
        weights = DOMAIN_WEIGHTS[domain]
        for ex in registry.iter_examples(
            weights, count=n, seed=args.seed + 100 * (i + 1), difficulties=registry.DIFFICULTIES
        ):
            examples.append(
                {
                    "instruction": ex["instruction"],
                    "prompt_kind": "plain",
                    "context": "",
                    "response": ex["response"],
                    "category": ex.get("category", ""),
                    "domain": ex.get("domain", domain),
                    "source": "synth",
                }
            )
            counts["synth"] += 1

    # ------------------------------------------------------ GSM8K training
    repeats = max(0, int(args.gsm8k_repeats))
    gsm_path = Path(args.gsm8k)
    if repeats > 0 and gsm_path.exists():
        pairs = sft.load_gsm8k_pairs(gsm_path)
        base = sft.examples_from_gsm8k_pairs(pairs)
        for r in range(repeats):
            for j, ex in enumerate(base):
                ex = dict(ex)
                ex["category"] = "gsm8k"
                examples.append(ex)
        counts["gsm8k"] += len(base) * repeats
        print(f"[sft-data] GSM8K train: {len(base)} examples x {repeats} repeats", flush=True)
    else:
        print(f"[sft-data] GSM8K skipped (repeats={repeats}, exists={gsm_path.exists()})", flush=True)

    # ----------------------------------------------------------- tool data
    scenarios = int(round(args.tool_scenarios * scale))
    if scenarios > 0:
        tool_ex = sft.make_tool_examples(scenarios, seed=args.seed + 7777)
        examples.extend(tool_ex)
        counts["tool"] += len(tool_ex)
        print(
            f"[sft-data] tool pairs: {len(tool_ex)} examples from {scenarios} scenarios",
            flush=True,
        )

    direct = int(round(args.tool_direct * scale))
    if direct > 0:
        exact_cats = [
            "story_qa",
            "code_output",
            *registry.CATEGORIES_BY_DOMAIN["math"],
            *registry.CATEGORIES_BY_DOMAIN["logic"],
        ]
        weights = {c: 1.0 for c in exact_cats}
        for ex in registry.iter_examples(
            weights, count=direct, seed=args.seed + 8888, difficulties=registry.DIFFICULTIES
        ):
            examples.append(
                {
                    "instruction": ex["instruction"],
                    "prompt_kind": "tools",
                    "context": "",
                    "response": ex["response"],
                    "category": "tool_direct",
                    "domain": ex.get("domain", "instruct"),
                    "source": "tool_direct",
                }
            )
            counts["tool_direct"] += 1

    # ---------------------------------------------------------- SmolTalk
    if not args.no_smoltalk and int(round(args.smoltalk * scale)) > 0:
        chat = sft.examples_from_smoltalk(int(round(args.smoltalk * scale)), seed=args.seed + 5)
        examples.extend(chat)
        counts["smoltalk"] += len(chat)
        print(f"[sft-data] SmolTalk single-turn: {len(chat)} examples", flush=True)

    n = sft.save_examples_jsonl(args.out, examples)
    by_cat = Counter(ex["category"] for ex in examples)
    print(
        f"[sft-data] wrote {n} examples to {args.out} in {time.time() - t0:.1f}s\n"
        f"  by source: {dict(counts)}\n"
        f"  by domain: {dict(Counter(ex['domain'] for ex in examples))}\n"
        f"  top categories: {by_cat.most_common(12)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
