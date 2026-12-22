"""Generate synthetic multi-step math word problems + GSM8K train trajectories.

Outputs tool-use SFT examples in two formats:
  * RUN_PY chain:  TOOL: RUN_PY(a0 = ...; a1 = ...; print(int(a1))) -> Answer
  * multi-step CALC: TOOL: CALC(expr) -> OBSERVATION -> ... -> Answer

Each synthetic problem is generated from a scenario template (2-5 steps) with
randomized names/numbers/phrasings and optional distractor sentences; every
chain is verified arithmetically before being emitted.

Usage: python scripts/make_synth_math_sft.py --synthetic 20000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pyarrow.parquet as pq  # noqa: E402

from loopmoe.tools import calc  # noqa: E402

NAMES = ["Ava", "Ben", "Chloe", "Daniel", "Eva", "Finn", "Grace", "Hugo", "Ivy", "Jack", "Kara",
         "Leo", "Mia", "Noah", "Olga", "Paul", "Quinn", "Rosa", "Sam", "Tina", "Uma", "Victor",
         "Wendy", "Xander", "Yara", "Zoe", "Liam", "Maya", "Owen", "Nora"]
PRON = {"Ava": "She", "Ben": "He", "Chloe": "She", "Daniel": "He", "Eva": "She", "Finn": "He",
        "Grace": "She", "Hugo": "He", "Ivy": "She", "Jack": "He", "Kara": "She", "Leo": "He",
        "Mia": "She", "Noah": "He", "Olga": "She", "Paul": "He", "Quinn": "They", "Rosa": "She",
        "Sam": "They", "Tina": "She", "Uma": "She", "Victor": "He", "Wendy": "She", "Xander": "He",
        "Yara": "She", "Zoe": "She", "Liam": "He", "Maya": "She", "Owen": "He", "Nora": "She"}
DISTRACTORS = ["There are 12 months in a year.", "A week has 7 days.", "There are 60 minutes in an hour.",
               "A dozen is 12 items.", "There are 24 hours in a day.", "A year has 4 seasons."]


def _name(rng):
    return rng.choice(NAMES)


# Each template returns (story, question, steps) where steps = [(expr_var, value), ...]
# expr_var uses x0, x1, ... for previous results.
def t_eggs(rng):
    n = rng.randint(12, 60)
    a = rng.randint(2, max(2, n // 4))
    b = rng.randint(2, max(2, (n - a) // 3))
    rem = n - a - b
    price = rng.randint(2, 6)
    nm = _name(rng); pr = PRON[nm]
    v = rng.choice([
        f"{nm}'s ducks lay {n} eggs per day. {pr} eats {a} for breakfast every morning and bakes muffins for friends every day with {b}. {pr} sells the remainder at the farmers' market daily for ${price} per fresh duck egg.",
        f"Every day, {nm}'s hens produce {n} eggs. {nm} uses {a} eggs for breakfast and {b} eggs for baking. The rest are sold at the market for ${price} each.",
    ])
    q = rng.choice([f"How much in dollars does {nm} make every day at the farmers' market?",
                    f"How much money does {nm} earn daily from selling the remaining eggs?"])
    return v, q, [(f"{n} - {a} - {b}", rem), (f"x0 * {price}", rem * price)]


def t_shopping(rng):
    qn = rng.randint(3, 12); p = rng.randint(4, 15); d = rng.randint(1, max(1, qn * p // 3))
    nm = _name(rng)
    v = rng.choice([
        f"{nm} buys {qn} notebooks at ${p} each. {nm} has a coupon for ${d} off the total purchase.",
        f"At the store, {nm} picks up {qn} pens that cost ${p} apiece and uses a ${d} discount coupon.",
    ])
    q = rng.choice([f"How much does {nm} pay after the coupon?", f"What is the final price {nm} pays?"])
    return v, q, [(f"{qn} * {p}", qn * p), (f"x0 - {d}", qn * p - d)]


def t_savings(rng):
    a = rng.randint(10, 50); w = rng.randint(3, 10); b = rng.randint(5, 40); e = rng.randint(5, max(5, a * w // 2))
    nm = _name(rng); pr = PRON[nm]
    v = rng.choice([
        f"{nm} saves ${a} every week for {w} weeks. {pr} also receives a ${b} birthday gift and spends ${e} on a present.",
        f"Each week {nm} puts ${a} into a piggy bank for {w} weeks. Then {nm} gets ${b} from a birthday and spends ${e}.",
    ])
    q = rng.choice([f"How much money does {nm} have left?", f"How much is left in {nm}'s savings?"])
    return v, q, [(f"{a} * {w}", a * w), (f"x0 + {b}", a * w + b), (f"x1 - {e}", a * w + b - e)]


def t_boxes(rng):
    g = rng.randint(2, 8); boxes = rng.randint(3, 12); total = g * boxes; price = rng.randint(2, 9)
    nm = _name(rng)
    v = rng.choice([
        f"{nm} has {total} apples and packs them into boxes of {g} apples each. {nm} sells each box for ${price}.",
        f"{nm} picks {total} oranges and fills boxes with {g} oranges per box. Each full box is sold for ${price}.",
    ])
    q = rng.choice([f"How much money does {nm} make if all boxes are sold?",
                    f"How much does {nm} earn from selling all the boxes?"])
    return v, q, [(f"{total} / {g}", boxes), (f"x0 * {price}", boxes * price)]


def t_speed(rng):
    s = rng.randint(30, 70); h = rng.randint(2, 6); r = rng.randint(5, 40)
    nm = _name(rng)
    v = rng.choice([
        f"{nm} drives at {s} miles per hour for {h} hours and then walks another {r} miles.",
        f"On a trip, {nm} travels at {s} miles per hour for {h} hours and then hikes {r} more miles.",
    ])
    q = rng.choice([f"How many miles did {nm} travel in total?", f"What is the total distance {nm} covered?"])
    return v, q, [(f"{s} * {h}", s * h), (f"x0 + {r}", s * h + r)]


def t_recipe(rng):
    base = 4; per = rng.randint(2, 6); mult = rng.randint(2, 5); n = base * mult; extra = rng.randint(1, 3)
    nm = _name(rng)
    v = rng.choice([
        f"A recipe that serves {base} people uses {per} cups of flour. {nm} wants to serve {n} people and adds {extra} extra cups for safety.",
        f"{per} cups of flour make a dish for {base} people. {nm} is cooking for {n} people and adds {extra} extra cups.",
    ])
    q = rng.choice([f"How many cups of flour does {nm} need in total?", f"How many cups of flour will {nm} use?"])
    return v, q, [(f"{n} / {base}", mult), (f"{per} * x0", per * mult), (f"x1 + {extra}", per * mult + extra)]


def t_pens(rng):
    g = rng.randint(2, 5); per = rng.randint(2, 6); a = rng.randint(2, 10); b = rng.randint(2, 12)
    p = g * per + a - b
    if p < 10:
        p += 10
        per = (p - a + b) // g
    nm = _name(rng); pr = PRON[nm]
    v = rng.choice([
        f"{nm} has {p} pens, gives {a} pens to friends, then buys {b} more. {pr} shares the pens equally among {g} siblings.",
        f"{nm} starts with {p} pens, hands out {a} to friends, and buys {b} new pens. Then {nm} splits them evenly between {g} siblings.",
    ])
    q = rng.choice([f"How many pens does each sibling get?", f"How many pens will each sibling receive?"])
    return v, q, [(f"{p} - {a}", p - a), (f"x0 + {b}", p - a + b), (f"x1 / {g}", (p - a + b) // g)]


def t_reading(rng):
    d = rng.randint(8, 25); n = rng.randint(3, 10); t = d * n + rng.randint(5, 40)
    nm = _name(rng)
    v = rng.choice([
        f"{nm} reads {d} pages per day for {n} days. The book has {t} pages.",
        f"A book has {t} pages. {nm} reads {d} pages each day for {n} days.",
    ])
    q = rng.choice([f"How many pages are left to read?", f"How many pages remain unread?"])
    return v, q, [(f"{d} * {n}", d * n), (f"{t} - x0", t - d * n)]


def t_fruit(rng):
    a = rng.randint(3, 12); b = rng.randint(3, 12); g = rng.randint(2, 5)
    k = (a + b) // g + rng.randint(1, 3)
    c = g * k - (a + b)
    nm = _name(rng)
    v = f"{nm} has {a} apples and {b} oranges. {nm} buys {c} more apples and shares all the fruit equally among {g} friends."
    q = rng.choice([f"How many fruits does each friend get?", f"How many pieces of fruit does each friend receive?"])
    return v, q, [(f"{a} + {b}", a + b), (f"x0 + {c}", a + b + c), (f"x1 / {g}", (a + b + c) // g)]


def t_tickets(rng):
    a = rng.randint(2, 6); p = rng.randint(5, 15); b = rng.randint(2, 6); q = rng.randint(3, 9)
    paid = a * p + b * q + rng.randint(5, 30)
    nm = _name(rng)
    v = f"{nm} buys {a} adult tickets at ${p} each and {b} child tickets at ${q} each. {nm} pays with ${paid}."
    qn = rng.choice([f"How much change does {nm} receive?", f"How much money does {nm} get back?"])
    return v, qn, [(f"{a} * {p}", a * p), (f"{b} * {q}", b * q), ("x0 + x1", a * p + b * q), (f"{paid} - x2", paid - (a * p + b * q))]


def t_water(rng):
    r = rng.randint(5, 20); m = rng.randint(3, 10); added = r * m; d = rng.randint(5, max(5, added - 2))
    v = f"A tank is empty. Water flows into it at {r} liters per minute for {m} minutes, then {d} liters are drained."
    q = rng.choice(["How many liters of water remain in the tank?", "How much water is left in the tank?"])
    return v, q, [(f"{r} * {m}", added), (f"x0 - {d}", added - d)]


def t_compare(rng):
    n = rng.randint(10, 50); m = rng.randint(3, 25)
    n1, n2 = rng.sample(NAMES, 2)
    v = f"{n1} has {n} stickers. {n2} has {m} more stickers than {n1}."
    q = rng.choice([f"How many stickers do {n1} and {n2} have altogether?", f"What is the total number of stickers they have?"])
    return v, q, [(f"{n} + {m}", n + m), (f"{n} + x0", n + (n + m))]


def t_stickers(rng):
    f = rng.randint(2, 8); k = rng.randint(2, 7); t = f * k + rng.randint(1, max(1, f * k // 2))
    nm = _name(rng)
    v = f"{nm} has {t} stickers and gives {k} stickers to each of {f} friends."
    q = rng.choice([f"How many stickers does {nm} have left?", f"How many stickers remain with {nm}?"])
    return v, q, [(f"{f} * {k}", f * k), (f"{t} - x0", t - f * k)]


def t_bags(rng):
    b = rng.randint(2, 6); a = rng.randint(4, 12); total = b * a; g = rng.randint(2, 5)
    k = max(1, total // g - rng.randint(1, 2))
    u = total - g * k
    nm = _name(rng)
    v = f"{nm} buys {b} bags of apples. Each bag contains {a} apples. {nm} uses {u} apples for a pie and divides the rest equally into {g} baskets."
    q = rng.choice(["How many apples are in each basket?", "How many apples does each basket hold?"])
    return v, q, [(f"{b} * {a}", total), (f"x0 - {u}", total - u), (f"x1 / {g}", (total - u) // g)]


def t_temp(rng):
    s = rng.randint(10, 40); inc = rng.randint(2, 6); h = rng.randint(2, 6); drop = rng.randint(2, 15)
    v = f"At 6 a.m. the temperature was {s} degrees Celsius. It rose by {inc} degrees each hour for {h} hours, then dropped by {drop} degrees in the evening."
    q = "What was the temperature in degrees Celsius after the drop?"
    return v, q, [(f"{s} + {inc} * {h}", s + inc * h), (f"x0 - {drop}", s + inc * h - drop)]


def t_printer(rng):
    p = rng.randint(10, 30); m = rng.randint(2, 6); j = rng.randint(2, max(2, p * m // 3))
    v = f"A printer prints {p} pages per minute. It runs for {m} minutes, but {j} pages get jammed and are unusable."
    q = rng.choice(["How many usable pages did the printer produce?", "How many good pages were printed?"])
    return v, q, [(f"{p} * {m}", p * m), (f"x0 - {j}", p * m - j)]


def t_students(rng):
    c = rng.randint(2, 6); per = rng.randint(3, 9); total = c * per; don = rng.randint(2, max(2, total // 3))
    v = f"There are {c} classes in a school, and each class has {per} students. {don} students are absent today."
    q = rng.choice(["How many students are present today?", "How many students are at school today?"])
    return v, q, [(f"{c} * {per}", total), (f"x0 - {don}", total - don)]


def t_taxi(rng):
    base = rng.randint(2, 5); per_mile = rng.randint(2, 4); miles = rng.randint(4, 12); tip = rng.randint(2, 8)
    nm = _name(rng)
    v = f"A taxi charges a ${base} base fare plus ${per_mile} per mile. {nm} rides {miles} miles and adds a ${tip} tip."
    q = rng.choice([f"How much does {nm} pay in total?", f"What is the total cost of {nm}'s ride?"])
    return v, q, [(f"{base} + {per_mile} * {miles}", base + per_mile * miles), (f"x0 + {tip}", base + per_mile * miles + tip)]


TEMPLATES = [t_eggs, t_shopping, t_savings, t_boxes, t_speed, t_recipe, t_pens, t_reading, t_fruit,
             t_tickets, t_water, t_compare, t_stickers, t_bags, t_temp, t_printer, t_students, t_taxi]

_ALLOWED = re.compile(r"^[\d\s+\-*/%().]+$")


def _subst(expr: str, values: list[int]) -> str:
    out = expr
    for j in range(len(values) - 1, -1, -1):
        out = re.sub(rf"\bx{j}\b", str(values[j]), out)
    return out


def _fmt(v) -> str:
    if isinstance(v, float) and abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return str(v)


def build_problem(rng):
    tmpl = rng.choice(TEMPLATES)
    story, question, steps = tmpl(rng)
    values: list[int] = []
    var_exprs: list[str] = []
    lit_exprs: list[str] = []
    for expr, val in steps:
        if not re.fullmatch(r"[x\d\s+\-*/%().]+", expr):
            return None
        lit = _subst(expr, values)
        if not _ALLOWED.match(lit):
            return None
        # evaluate literal step
        try:
            got = calc.evaluate(lit)
            got_v = float(got) if not isinstance(got, (int, float)) else got
        except Exception:
            return None
        if abs(float(got_v) - float(val)) > 1e-6:
            return None
        lit_exprs.append(lit)
        var_exprs.append(expr)
        values.append(int(val) if float(val).is_integer() else val)
    if not values:
        return None
    gold = _fmt(values[-1])
    if rng.random() < 0.15:
        story = rng.choice(DISTRACTORS) + " " + story
    instr = " ".join(f"{story} {question}".split())
    prog_exprs = [re.sub(r"\bx(\d+)\b", r"a\1", e) for e in var_exprs]
    prog = "; ".join(f"a{i} = {e}" for i, e in enumerate(prog_exprs)) + f"; print(int(a{len(prog_exprs) - 1}))"
    return instr, gold, lit_exprs, values, prog


def synth_examples(rng, n_problems: int):
    out = []
    made = 0
    tries = 0
    while made < n_problems and tries < n_problems * 5:
        tries += 1
        built = build_problem(rng)
        if built is None:
            continue
        instr, gold, lit_exprs, values, prog = built
        made += 1
        if rng.random() < 0.5:
            # RUN_PY chain
            call = f"TOOL: RUN_PY({prog})"
            out.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                        "category": "synth_math_tool", "domain": "math", "source": "synth_math_runpy"})
            out.append({"instruction": instr, "prompt_kind": "tools", "context": f"{call}\nOBSERVATION: {gold}",
                        "response": f"Answer: {gold}", "category": "synth_math_answer", "domain": "math",
                        "source": "synth_math_runpy"})
        else:
            # multi-step CALC with observations
            ctx = ""
            for j, (lit, val) in enumerate(zip(lit_exprs, values)):
                obs = _fmt(val)
                call = f"TOOL: CALC({lit})"
                out.append({"instruction": instr, "prompt_kind": "tools", "context": ctx, "response": call,
                            "category": "synth_calc_step", "domain": "math", "source": "synth_math_calc"})
                ctx = (ctx + "\n" if ctx else "") + f"{call}\nOBSERVATION: {obs}"
            out.append({"instruction": instr, "prompt_kind": "tools", "context": ctx, "response": f"Answer: {gold}",
                        "category": "synth_calc_answer", "domain": "math", "source": "synth_math_calc"})
    return out, made


_ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_GOLD = re.compile(r"####\s*([\-0-9.,]+)")


def gsm8k_calc_examples():
    """Convert GSM8K train annotation chains into multi-step CALC trajectories."""
    d = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "train.parquet")).read().to_pydict()
    out = []
    kept = 0
    for q, a in zip(d["question"], d["answer"]):
        q1 = " ".join(str(q).split())
        m = _GOLD.search(str(a))
        if not m or not q1:
            continue
        gold = m.group(1).replace(",", "").strip()
        anns = [(x.group(1).strip().replace(",", ""), x.group(2).strip()) for x in _ANN.finditer(str(a))]
        if not anns:
            continue
        steps = []
        ok = True
        for expr, val in anns:
            expr = re.sub(r"\s+", " ", expr).strip()
            if not _ALLOWED.match(expr):
                ok = False
                break
            try:
                got = calc.evaluate(expr)
            except Exception:
                ok = False
                break
            v = _fmt(got)
            v_ann = val.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
            try:
                if abs(float(v) - float(v_ann)) > 1e-6:
                    ok = False
                    break
            except ValueError:
                ok = False
                break
            steps.append((expr, v))
        if not ok or not steps or steps[-1][1] != gold:
            continue
        ctx = ""
        for expr, v in steps:
            call = f"TOOL: CALC({expr})"
            out.append({"instruction": q1, "prompt_kind": "tools", "context": ctx, "response": call,
                        "category": "gsm8k_calc_step", "domain": "math", "source": "gsm8k_train_calc"})
            ctx = (ctx + "\n" if ctx else "") + f"{call}\nOBSERVATION: {v}"
        out.append({"instruction": q1, "prompt_kind": "tools", "context": ctx, "response": f"Answer: {gold}",
                    "category": "gsm8k_calc_answer", "domain": "math", "source": "gsm8k_train_calc"})
        kept += 1
    return out, kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=20000)
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "synth_math_sft.jsonl"))
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    syn, made = synth_examples(rng, args.synthetic)
    gsm_calc, kept = gsm8k_calc_examples()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in syn + gsm_calc:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[synth-math] problems={made} synth_examples={len(syn)} gsm8k_calc_problems={kept} "
          f"gsm8k_calc_examples={len(gsm_calc)} total={len(syn) + len(gsm_calc)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
