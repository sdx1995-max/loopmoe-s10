"""Build a fresh unseen evaluation set (new seed, new instances, novel OOD-style items).

Output JSONL fields:
  id, category, prompt, gold, check {type, accept?}, route_group, meta

Run:
  python scripts/make_fresh_unseen.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe.eval import EVAL_SEED, build_eval_bank  # noqa: E402
from loopmoe.longctx import load_val_docs  # noqa: E402
from loopmoe.synthetic import logic_gen  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools.solvers import solve_symbolic  # noqa: E402

SEED = 20261223
DATE_TAG = "2026-12-23"


def norm(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def item(i, category, prompt, gold, check, route_group, meta=None):
    return {
        "id": f"fresh_{i:03d}",
        "category": category,
        "prompt": prompt,
        "gold": str(gold),
        "check": check,
        "route_group": route_group,
        "meta": meta or {},
    }


def make_math_word(rng):
    rows = []
    names = ["Mira", "Dario", "Tomas", "Nadia", "Leo", "Elara", "Hugo", "Rosa"]
    for t in range(10):
        name = rng.choice(names)
        if t % 5 == 0:
            b = rng.randint(4, 13)
            m = rng.randint(6, 15)
            s = rng.randint(15, b * m - 10)
            text = (f"{name} baked {b} trays of {m} cookies each and sold {s} cookies at the market. "
                    f"How many cookies are left?")
            gold = b * m - s
        elif t % 5 == 1:
            b = rng.randint(5, 14)
            m = rng.randint(8, 18)
            s = rng.randint(20, b * m - 15)
            text = (f"A store received {b} boxes with {m} bottles in each box. "
                    f"It sold {s} bottles on Monday. How many bottles are left?")
            gold = b * m - s
        elif t % 5 == 2:
            a = rng.randint(12, 45)
            b = rng.randint(3, 9)
            m = rng.randint(4, 12)
            text = (f"{name} had {a} stickers and bought {b} more packs with {m} stickers each. "
                    f"How many stickers does {name} have now?")
            gold = a + b * m
        elif t % 5 == 3:
            m = rng.randint(20, 90)
            b = rng.randint(3, 8)
            s = rng.randint(10, m * b - 10)
            text = (f"A tank holds {m} liters when full. It is filled {b} times and then {s} liters are drained. "
                    f"How many liters remain?")
            gold = m * b - s
        else:
            p = rng.randint(8, 25)
            d = rng.randint(4, 10)
            r = rng.randint(5, 30)
            text = (f"{name} read {p} pages each day for {d} days and then read {r} more pages. "
                    f"How many pages did {name} read in total?")
            gold = p * d + r
        prompt = f"Solve the word problem. {text} Answer with the number only."
        rows.append(item(0, "math_word", prompt, gold, {"type": "numeric"}, "core"))
    return rows


def make_math_direct(rng):
    rows = []
    for _ in range(5):
        a, b, c = rng.randint(12, 89), rng.randint(3, 12), rng.randint(2, 9)
        kind = rng.choice(["mul_add", "mul_sub", "add_mul"])
        if kind == "mul_add":
            prompt, gold = f"What is {a} * {b} + {c}?", a * b + c
        elif kind == "mul_sub":
            prompt, gold = f"What is {a} * {b} - {c}?", a * b - c
        else:
            prompt, gold = f"What is {a} + {b} * {c}?", a + b * c
        rows.append(item(0, "math_direct", prompt, str(gold), {"type": "numeric"}, "core"))
    return rows


def make_logic_gen(rng, existing=None):
    existing = existing or set()
    rows = []
    seen = set()
    cats = [("logic_mod", "logic_calc"), ("logic_bool", "logic_calc"),
            ("logic_truth", "logic_calc"), ("knights", "run_py")]
    diffs = ["easy", "medium", "hard"]
    for cat, group in cats:
        gen_cat = "logic_knights" if cat == "knights" else cat
        n = 6 if cat == "knights" else 5
        i = 0
        guard = 0
        while i < n and guard < 5000:
            guard += 1
            task = logic_gen.generate(gen_cat, diffs[i % 3], rng)
            instr, resp = task["instruction"], task["response"]
            key = norm(instr)
            if key in existing or key in seen:
                continue
            seen.add(key)
            if cat == "logic_truth":
                gold = re.search(r"Answer:\s*([01]+)", resp).group(1)
                check = {"type": "exact"}
            elif cat == "logic_bool":
                gold = re.search(r"####\s*(-?[0-9]+)", resp).group(1)
                check = {"type": "exact"}
            elif cat == "logic_mod":
                gold = re.search(r"####\s*(-?[0-9]+)", resp).group(1)
                check = {"type": "numeric"}
            else:
                gold = re.search(r"Answer:\s*(.+)$", resp, re.MULTILINE).group(1).strip()
                check = {"type": "roles"}
            rows.append(item(0, cat, instr, gold, check, group, {"difficulty": diffs[i % 3]}))
            i += 1
        if i < n:
            raise RuntimeError(f"could not generate {n} unseen instances for {cat}")
    return rows


def make_multihop(rng):
    rows = []
    for n in [rng.randint(37, 130) for _ in range(3)]:
        rows.append(item(0, "multihop", f"Compute the sum of squares from 1 to {n}.",
                         str(sum(x * x for x in range(1, n + 1))), {"type": "numeric"}, "run_py"))
    for n in [rng.randint(8, 12) for _ in range(2)]:
        gold = 1
        for x in range(1, n + 1):
            gold *= x
        rows.append(item(0, "multihop", f"Compute the product of all integers from 1 to {n}.",
                         str(gold), {"type": "numeric"}, "run_py"))
    for _ in range(3):
        n = rng.randint(350, 1600)
        k = rng.randint(4, 19)
        rows.append(item(0, "multihop", f"How many integers from 1 to {n} are divisible by {k}?",
                         str(n // k), {"type": "numeric"}, "run_py"))
    return rows


def make_story(rng):
    stories = [
        ("Mira left her green scarf on the wooden bench near the river. Her cousin Dario found it "
         "and carried it home in his red backpack. Where did Dario carry the scarf?",
         "backpack", ["backpack"]),
        ("During the storm, the lighthouse keeper switched on the amber lamp so the fishing boats "
         "could find the harbor. Which lamp did the keeper switch on?",
         "amber", ["amber"]),
        ("Tomas planted four tulip bulbs in a clay pot and placed the pot on the kitchen windowsill. "
         "He watered the soil every Tuesday. What kind of flowers did Tomas plant?",
         "tulips", ["tulip", "tulips"]),
        ("The museum's oldest clock was built in 1783 by a watchmaker named Elara. It still chimes "
         "at noon every day. Who built the clock?",
         "Elara", ["elara"]),
        ("A small ferry leaves the island at dawn and reaches the mainland after forty minutes. "
         "The passengers watch dolphins from the upper deck. How long is the ferry trip?",
         "forty minutes", ["forty minutes", "40 minutes"]),
        ("Nadia painted a blue sailboat on the cover of her notebook. Her brother Leo added three "
         "white seagulls above the boat. How many seagulls did Leo add?",
         "three", ["three", "3"]),
    ]
    rows = []
    for story, gold, accept in stories:
        prompt = f"Read the story and answer the question.\n\n{story}\nAnswer with one word or short phrase."
        rows.append(item(0, "story_qa", prompt, gold, {"type": "one_of", "accept": accept}, "core"))
    return rows


def make_instruct(rng):
    rows = [
        item(0, "instruct",
             "Sort these words alphabetically: pear, apple, orange, banana. Answer with the words separated by commas.",
             "apple, banana, orange, pear",
             {"type": "sequence", "accept": ["apple", "banana", "orange", "pear"]}, "core"),
        item(0, "instruct", "Convert this sentence to uppercase: the river flows north.",
             "THE RIVER FLOWS NORTH", {"type": "contains"}, "core"),
        item(0, "instruct", "Reverse the word lighthouse.",
             "esuohtgil", {"type": "contains"}, "core"),
        item(0, "instruct", "How many times does the letter e appear in the word greenhouse?",
             "3", {"type": "numeric"}, "core"),
        item(0, "instruct",
             "Which word is the opposite of ancient? Choose from: modern, tiny, loud, smooth. Answer with the word.",
             "modern", {"type": "one_of", "accept": ["modern"]}, "core"),
        item(0, "instruct", "What is the plural of cactus?",
             "cacti", {"type": "one_of", "accept": ["cacti", "cactuses"]}, "core"),
    ]
    return rows


def make_solvers(rng):
    rows = []
    # boolean expressions (all verified against the deterministic solver)
    bool_exprs = [
        "not ( True and False ) or ( False and True )",
        "( not False ) and ( True or False ) and ( not True )",
        "not ( ( False or False ) and ( True or False ) )",
    ]
    for expr in bool_exprs:
        prompt = f"{expr} is"
        gold = solve_symbolic(prompt)
        assert gold is not None, prompt
        rows.append(item(0, "solver_boolean", prompt, gold[1], {"type": "exact"}, "solver"))
    # arithmetic expressions ending in '='
    arith_exprs = [
        "(48 + 17 * 6 - 29) % 23",
        "((14 - 5) * (37 + 8)) % 19",
        "91 + 13 * 7 - 144 % 10",
    ]
    for expr in arith_exprs:
        prompt = f"{expr} ="
        gold = str(eval(expr, {"__builtins__": {}}, {}))
        got = solve_symbolic(prompt)
        assert got is not None and got[1] == gold, (prompt, got, gold)
        rows.append(item(0, "solver_arith", prompt, gold, {"type": "numeric"}, "solver"))
    # ordering puzzles
    order_specs = [
        (
            "a scarlet kite, a copper bell, and a silver cup",
            [
                "The copper bell is to the right of the scarlet kite.",
                "The silver cup is to the right of the copper bell.",
                "The scarlet kite is leftmost.",
            ],
            [
                ("A", "the silver cup is leftmost", False),
                ("B", "the scarlet kite is second from the left", False),
                ("C", "the copper bell is second from the left", True),
            ],
        ),
        (
            "a wooden clock, a glass vase, and a brass lamp",
            [
                "The wooden clock is less expensive than the glass vase.",
                "The brass lamp is more expensive than the glass vase.",
                "The wooden clock is cheapest.",
            ],
            [
                ("A", "the brass lamp is cheapest", False),
                ("B", "the glass vase is most expensive", False),
                ("C", "the brass lamp is most expensive", True),
            ],
        ),
        (
            "a red notebook, a green folder, and a blue binder",
            [
                "The green folder is to the left of the blue binder.",
                "The blue binder is rightmost.",
                "The red notebook is leftmost.",
            ],
            [
                ("A", "the green folder is second from the left", True),
                ("B", "the blue binder is leftmost", False),
                ("C", "the red notebook is rightmost", False),
            ],
        ),
    ]
    for items_txt, constraints, opts in order_specs:
        prompt = (
            "The following is a description of a set of three objects arranged in a fixed order: "
            f"{items_txt}. " + " ".join(constraints) + " Which of the following is true? Options: "
            + " ".join(f"({l}) {body}." for l, body, _ in opts)
        )
        gold = solve_symbolic(prompt)
        expected = next(f"({l})" for l, _, ok in opts if ok)
        assert gold is not None and gold[1] == expected, (prompt, gold, expected)
        rows.append(item(0, "solver_order", prompt, expected, {"type": "exact"}, "solver"))
    # object counting
    count_specs = [
        ("I have five apples, three bananas and seven oranges and one guitar. How many fruits do I have?", "15"),
        ("I have two cats and four dogs and three violins. How many animals do I have?", "6"),
        ("I have one piano, three drums and two flutes. How many musical instruments do I have?", "6"),
    ]
    for prompt, expected in count_specs:
        got = solve_symbolic(prompt)
        assert got is not None and got[1] == expected, (prompt, got, expected)
        rows.append(item(0, "solver_count", prompt, expected, {"type": "numeric"}, "solver"))
    return rows


def make_search(rng=None):
    fixed = {
        "wiki": [
            "Search Wikipedia for the Great Barrier Reef.",
            "Search Wikipedia for the history of the printing press.",
        ],
        "code": [
            "Search Stack Overflow for python dictionary sorting.",
            "Search Stack Overflow for bash arrays.",
        ],
        "science": [
            "Find scientific papers about black hole mergers.",
            "Search the science corpus for RNA interference.",
        ],
        "books": [
            "Find books about Treasure Island.",
            "Search the books library for Charles Dickens novels.",
        ],
        "general_qa": [
            "Ask the general Q&A: why do cats purr",
            "Search general questions for how to improve sleep quality.",
        ],
    }
    rows = []
    for group, prompts in fixed.items():
        for p in prompts:
            rows.append(item(0, "search_tools", p, f"search_{group}",
                             {"type": "search", "group": group}, "search", {"group": group}))
    return rows


def make_helpers(rng=None):
    rows = [
        item(0, "helper_tools", "Convert 27 Celsius to Fahrenheit.", "80.6",
             {"type": "contains"}, "helper", {"tool": "unit_convert"}),
        item(0, "helper_tools", "Convert 150 kilometers to miles.", "93.2057",
             {"type": "contains"}, "helper", {"tool": "unit_convert"}),
        item(0, "helper_tools", "What day of the week is 2027-03-15?",
             date(2027, 3, 15).strftime("%A"), {"type": "contains"}, "helper", {"tool": "date"}),
        item(0, "helper_tools", "How many days between 2026-01-01 and 2026-12-25?",
             str((date(2026, 12, 25) - date(2026, 1, 1)).days), {"type": "numeric"}, "helper", {"tool": "date"}),
    ]
    return rows


def make_passkey(rng, tok):
    docs = load_val_docs(str(ROOT / "data" / "longctx" / "val.jsonl"), n=12)
    rows = []
    used_keys = set()
    for T in (2048, 4096, 8192):
        for depth in (0.1, 0.5, 0.9):
            key = str(rng.randint(200000, 999999))
            while key in used_keys:
                key = str(rng.randint(200000, 999999))
            used_keys.add(key)
            filler = docs[(int(depth * 10) + T // 1024 + 3) % len(docs)]
            n_ctx = T - 40
            n_prefix = int(n_ctx * depth)
            text_a = tok.decode(filler[:n_prefix])
            text_b = tok.decode(filler[n_prefix:n_ctx])
            sentence = f" The secret passkey is {key}. Remember this passkey. "
            prompt = (
                "Read the text and answer the question.\n\n" + text_a + sentence + text_b
                + "\n\nWhat is the secret passkey? Answer with the number only."
            )
            rows.append(item(0, "passkey", prompt, key, {"type": "contains"}, "passkey",
                             {"T": T, "depth": depth, "key": key}))
    return rows


def collect_existing_prompts():
    existing = set()
    files = [
        "data/sft/logic_calc_sft.jsonl",
        "data/sft/runpy_sft.jsonl",
        "data/sft/runpy_sft_v2.jsonl",
        "data/sft/search_tools_sft.jsonl",
        "data/sft/s10_st4_e5.jsonl",
        "data/sft/recovery_mix.jsonl",
        "data/sft/recovery_mix2.jsonl",
        "data/sft/gsm8k_sft.jsonl",
        "data/sft/gsm8k_cot_sft.jsonl",
    ]
    checked_files = []
    for rel in files:
        p = ROOT / rel
        if not p.exists():
            continue
        checked_files.append(rel)
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for k in ("instruction", "prompt"):
                    if isinstance(row.get(k), str):
                        existing.add(norm(row[k]))
    return existing, checked_files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "eval" / f"fresh_unseen_{DATE_TAG}.jsonl"))
    args = ap.parse_args(argv)
    rng = random.Random(SEED)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    # Existing prompts (training/eval data + official eval bank) for the dedup gate
    existing, checked_files = collect_existing_prompts()
    bank = build_eval_bank(tok, domains=None, tasks_per_bucket=24, seed=EVAL_SEED)
    for _dom, bmap in bank.items():
        for _b, ts in bmap.items():
            for t in ts:
                existing.add(norm(t.prompt))
    rows = []
    for fn in (make_math_word, make_math_direct, None, make_multihop,
               make_story, make_instruct, make_solvers, make_search, make_helpers):
        if fn is None:
            rows.extend(make_logic_gen(rng, existing))
        else:
            rows.extend(fn(rng))
    rows.extend(make_passkey(rng, tok))
    for i, row in enumerate(rows, 1):
        row["id"] = f"fresh_{i:03d}"

    overlaps = [r["id"] for r in rows if norm(r["prompt"]) in existing]
    print(f"[fresh] built {len(rows)} items; overlap check vs {len(checked_files)} files + eval bank "
          f"({len(existing)} prompts): overlaps={len(overlaps)} {overlaps[:5]}", flush=True)
    if overlaps:
        raise SystemExit(f"overlap detected: {overlaps[:10]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"[fresh] categories: {dict(Counter(r['category'] for r in rows))}", flush=True)
    print(f"[fresh] wrote {out} ({out.stat().st_size / 1024:.1f} KiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
