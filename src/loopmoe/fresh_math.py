"""Fresh procedural math generator for selective expert training (2026-12-24).

Every instance is generated from randomized templates with a private RNG stream
and de-duplicated against a forbidden set (existing SFT data + eval prompts).
Nothing is read from the old math SFT files: all questions, numbers, names and
solutions are new.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

NAMES = [
    "Mira", "Dario", "Tomas", "Nadia", "Leo", "Elara", "Hugo", "Rosa", "Iris", "Omar",
    "Kira", "Noah", "Mina", "Arjun", "Tessa", "Milo", "Zara", "Felix", "Lina", "Marco",
    "Selma", "Otis", "Pia", "Ravi", "Vera", "Wes", "Yara", "Nico", "Cora", "Dante",
    "Esme", "Gideon", "Hana", "Ivo", "Juno", "Kofi", "Lola", "Marek", "Noor", "Orla",
    "Pablo", "Quinn", "Reza", "Sara", "Theo", "Uma", "Viktor", "Willa", "Xenia", "Yusuf",
]
ITEMS = [
    "muffins", "bottles", "stickers", "pencils", "cupcakes", "chairs", "books", "apples",
    "oranges", "cookies", "coins", "seashells", "marbles", "stamps", "cartons", "notebooks",
]

_WRAP_BARE = [
    "{q}",
    "{q}",
    "{q}",
    "{q}",
]
_WRAP_VARIANTS = [
    "Solve the word problem. {q}",
    "Solve the word problem. {q} Answer with the number only.",
    "Question: {q}",
    "Read the problem and solve it: {q}",
    "A word problem: {q}",
]


def _norm(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def _fmt(x) -> str:
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


class FreshMathGenerator:
    """Endless generator of unique math SFT examples (plain prompt_kind)."""

    def __init__(self, seed: int = 20261224, forbidden_prompts: Optional[Iterable[str]] = None):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.forbidden: Set[str] = {_norm(p) for p in (forbidden_prompts or [])}
        self._seen_hashes: Set[int] = set()
        self.counts: Counter = Counter()
        self.families: Counter = Counter()

    # ------------------------------------------------------------ uniqueness
    def _claim(self, instruction: str) -> bool:
        key = _norm(instruction)
        if key in self.forbidden:
            return False
        h = hash(key)
        if h in self._seen_hashes:
            return False
        self._seen_hashes.add(h)
        return True

    # ------------------------------------------------------------ word problems
    def _word_case(self) -> Tuple[str, List[str], str, str]:
        rng = self.rng
        name = rng.choice(NAMES)
        name2 = rng.choice([n for n in NAMES if n != name])
        t = rng.randrange(30)

        if t == 0:
            m, b, k = rng.randint(6, 15), rng.randint(4, 13), rng.randint(3, 30)
            a = b * m
            ans = a + k
            q = (f"A bakery packs {m} muffins into each box. This morning it filled {b} boxes, "
                 f"and {k} muffins were left over from yesterday. How many muffins are there in total?")
            steps = [f"Step 1: Muffins in boxes: {m} × {b} = {a}.", f"Step 2: Total muffins: {a} + {k} = {ans}."]
        elif t == 1:
            b, m = rng.randint(5, 14), rng.randint(8, 20)
            s = rng.randint(20, b * m - 15)
            ans = b * m - s
            q = (f"A delivery truck brought {b} crates, each holding {m} bottles. The shop sold {s} bottles "
                 f"during the weekend. How many bottles remain?")
            steps = [f"Step 1: Bottles delivered: {b} × {m} = {b * m}.",
                     f"Step 2: Bottles remaining: {b * m} - {s} = {ans}."]
        elif t == 2:
            a, p, m = rng.randint(12, 60), rng.randint(3, 9), rng.randint(4, 13)
            ans = a + p * m
            q = (f"{name} already had {a} stickers. Then {name} bought {p} packets, each with {m} stickers. "
                 f"How many stickers does {name} have now?")
            steps = [f"Step 1: Stickers from packets: {p} × {m} = {p * m}.",
                     f"Step 2: Total stickers: {a} + {p * m} = {ans}."]
        elif t == 3:
            m, b = rng.randint(20, 90), rng.randint(3, 8)
            s = rng.randint(15, m * b - 10)
            ans = m * b - s
            q = (f"A water tank holds {m} liters when full. A pump adds a full tank {b} times, and then {s} liters "
                 f"are used for the garden. How many liters are left?")
            steps = [f"Step 1: Water pumped: {m} × {b} = {m * b}.",
                     f"Step 2: Liters left: {m * b} - {s} = {ans}."]
        elif t == 4:
            p, d, r = rng.randint(8, 30), rng.randint(4, 12), rng.randint(5, 35)
            ans = p * d + r
            q = (f"Every evening {name} reads {p} pages. After {d} days, {name} also read {r} pages on a rainy "
                 f"afternoon. How many pages did {name} read in all?")
            steps = [f"Step 1: Pages in the evenings: {p} × {d} = {p * d}.",
                     f"Step 2: Total pages: {p * d} + {r} = {ans}."]
        elif t == 5:
            a, p1, c, p2 = rng.randint(20, 90), rng.randint(8, 19), rng.randint(15, 70), rng.randint(4, 11)
            ans = a * p1 + c * p2
            q = (f"A school sold {a} adult tickets at {p1} dollars each and {c} child tickets at {p2} dollars each. "
                 f"How much money did the school collect?")
            steps = [f"Step 1: Adult tickets: {a} × {p1} = {a * p1}.",
                     f"Step 2: Child tickets: {c} × {p2} = {c * p2}.",
                     f"Step 3: Total money: {a * p1} + {c * p2} = {ans}."]
        elif t == 6:
            c, f = rng.randint(5, 16), rng.randint(8, 24)
            k = rng.randint(10, c * f - 15)
            ans = c * f - k
            q = (f"A farmer picked {c} crates of apples with {f} apples per crate. {k} apples were too bruised "
                 f"to sell. How many good apples are left?")
            steps = [f"Step 1: Apples picked: {c} × {f} = {c * f}.",
                     f"Step 2: Good apples: {c * f} - {k} = {ans}."]
        elif t == 7:
            n, s = rng.randint(4, 12), rng.randint(24, 60)
            taken = rng.randint(10, n * s - 20)
            ans = n * s - taken
            q = (f"There are {n} buses going on a trip. Each bus has {s} seats, and {taken} seats are already "
                 f"taken by teachers. How many seats remain for students?")
            steps = [f"Step 1: Total seats: {n} × {s} = {n * s}.",
                     f"Step 2: Seats remaining: {n * s} - {taken} = {ans}."]
        elif t == 8:
            a, w, k = rng.randint(20, 150), rng.randint(4, 15), rng.randint(5, 20)
            ans = a + w * k
            q = (f"At the start of the year {name} had {a} dollars in a jar. Every week {name} adds {w} dollars. "
                 f"How much money is in the jar after {k} weeks?")
            steps = [f"Step 1: Money added: {w} × {k} = {w * k}.",
                     f"Step 2: Total money: {a} + {w * k} = {ans}."]
        elif t == 9:
            m, b = rng.randint(60, 180), rng.randint(4, 12)
            h = rng.randint(60, b * m - 60)
            ans = b * m - h
            q = (f"A recipe uses {m} grams of flour for one loaf. {name} wants to bake {b} loaves and already "
                 f"has {h} grams of flour. How much more flour is needed?")
            steps = [f"Step 1: Flour needed: {m} × {b} = {m * b}.",
                     f"Step 2: More flour needed: {m * b} - {h} = {ans}."]
        elif t == 10:
            r, p = rng.randint(4, 12), rng.randint(6, 18)
            d = rng.randint(5, r * p - 5)
            ans = r * p - d
            q = (f"A garden has {r} rows with {p} tomato plants in each row. {d} plants did not grow. "
                 f"How many tomato plants grew?")
            steps = [f"Step 1: Plants planted: {r} × {p} = {r * p}.",
                     f"Step 2: Plants that grew: {r * p} - {d} = {ans}."]
        elif t == 11:
            b, m, e = rng.randint(5, 18), rng.randint(10, 30), rng.randint(4, 25)
            ans = b * m + e
            q = (f"A library received {b} boxes of books with {m} books in each box. It also got {e} extra books "
                 f"as a gift. How many books did the library receive in total?")
            steps = [f"Step 1: Books in boxes: {b} × {m} = {b * m}.",
                     f"Step 2: Total books: {b * m} + {e} = {ans}."]
        elif t == 12:
            p, m = rng.randint(4, 14), rng.randint(6, 24)
            d = rng.randint(8, p * m - 5)
            ans = p * m - d
            q = (f"A sports team bought {p} packs of water, with {m} bottles in each pack. After practice, "
                 f"{d} bottles were drunk. How many bottles are left?")
            steps = [f"Step 1: Bottles bought: {p} × {m} = {p * m}.",
                     f"Step 2: Bottles left: {p * m} - {d} = {ans}."]
        elif t == 13:
            a, b, m = rng.randint(15, 60), rng.randint(3, 9), rng.randint(6, 16)
            g = rng.randint(10, a + b * m - 10)
            ans = a + b * m - g
            q = (f"A teacher had {a} pencils in a drawer and bought {b} boxes with {m} pencils each. Then {g} "
                 f"pencils were given to students. How many pencils remain?")
            steps = [f"Step 1: Pencils bought: {b} × {m} = {b * m}.",
                     f"Step 2: Total before giving: {a} + {b * m} = {a + b * m}.",
                     f"Step 3: Pencils remaining: {a + b * m} - {g} = {ans}."]
        elif t == 14:
            price, disc, qty = rng.randint(25, 120), rng.randint(4, 20), rng.randint(2, 7)
            if disc >= price - 5:
                disc = price // 3
            sale = price - disc
            ans = sale * qty
            q = (f"A jacket costs {price} dollars. The store takes {disc} dollars off the price for a sale. "
                 f"{name} buys {qty} jackets at the sale price. How much does {name} pay in total?")
            steps = [f"Step 1: Sale price: {price} - {disc} = {sale}.",
                     f"Step 2: Total paid: {sale} × {qty} = {ans}."]
        elif t == 15:
            s, h, e = rng.randint(8, 24), rng.randint(2, 7), rng.randint(3, 30)
            ans = s * h + e
            q = (f"A cyclist rides {s} kilometers per hour for {h} hours and then rides {e} more kilometers. "
                 f"How far does the cyclist travel in total?")
            steps = [f"Step 1: Distance in hours: {s} × {h} = {s * h}.",
                     f"Step 2: Total distance: {s * h} + {e} = {ans}."]
        elif t == 16:
            r, h, b = rng.randint(12, 35), rng.randint(15, 45), rng.randint(20, 200)
            ans = r * h + b
            q = (f"{name} earns {r} dollars per hour and works {h} hours. A bonus of {b} dollars is added. "
                 f"How much does {name} earn in total?")
            steps = [f"Step 1: Pay for hours: {r} × {h} = {r * h}.",
                     f"Step 2: Total earnings: {r * h} + {b} = {ans}."]
        elif t == 17:
            w, l = rng.randint(4, 18), rng.randint(5, 22)
            ans = w * l
            q = (f"A rectangular garden is {w} meters wide and {l} meters long. What is the area of the garden "
                 f"in square meters?")
            steps = [f"Step 1: Area = width × length = {w} × {l} = {ans}."]
        elif t == 18:
            avg = rng.randint(65, 92)
            a, b = rng.randint(50, 100), rng.randint(50, 100)
            c = 3 * avg - a - b
            if c < 0 or c > 100:
                a, b, c = avg - 5, avg + 3, avg + 2
            ans = avg
            q = f"{name} scored {a}, {b}, and {c} on three quizzes. What is the average score?"
            steps = [f"Step 1: Sum: {a} + {b} + {c} = {a + b + c}.",
                     f"Step 2: Average: {a + b + c} ÷ 3 = {ans}."]
        elif t == 19:
            n = rng.randint(3, 9)
            unit = rng.randint(2, 7)
            c = n * unit
            m = rng.randint(4, 13)
            ans = unit * m
            q = (f"{n} notebooks cost {c} dollars in total. At the same price, how much do {m} notebooks cost?")
            steps = [f"Step 1: Price per notebook: {c} ÷ {n} = {unit}.",
                     f"Step 2: Cost of {m} notebooks: {unit} × {m} = {ans}."]
        elif t == 20:
            a, b = rng.randint(10, 60), rng.randint(5, 40)
            ans = 2 * a + b
            q = (f"{name} has {a} marbles. {name2} has {b} more marbles than {name}. "
                 f"How many marbles do they have together?")
            steps = [f"Step 1: {name2}'s marbles: {a} + {b} = {a + b}.",
                     f"Step 2: Total marbles: {a} + {a + b} = {ans}."]
        elif t == 21:
            a, d, k = rng.randint(8, 40), rng.randint(2, 12), rng.randint(3, 15)
            ans = a + d + k
            q = (f"{name} is {a} years old. {name2} is {d} years older than {name}. "
                 f"How old will {name2} be in {k} years?")
            steps = [f"Step 1: {name2}'s age now: {a} + {d} = {a + d}.",
                     f"Step 2: Age in {k} years: {a + d} + {k} = {ans}."]
        elif t == 22:
            r, c = rng.randint(5, 14), rng.randint(8, 20)
            n = r * c + rng.randint(5, 40)
            ans = n - r * c
            q = (f"A hall needs {n} chairs for a meeting. There are {r} rows with {c} chairs in each row already "
                 f"set up. How many more chairs are needed?")
            steps = [f"Step 1: Chairs set up: {r} × {c} = {r * c}.",
                     f"Step 2: More chairs needed: {n} - {r * c} = {ans}."]
        elif t == 23:
            l, w = rng.randint(3, 8), rng.randint(3, 10)
            h = rng.randint(2, w * l - 2)
            ans = w * l - h
            q = (f"One wall needs {l} liters of paint. {name} must paint {w} walls and already has {h} liters. "
                 f"How many more liters are needed?")
            steps = [f"Step 1: Paint needed: {l} × {w} = {w * l}.",
                     f"Step 2: More paint needed: {w * l} - {h} = {ans}."]
        elif t == 24:
            h, e, d = rng.randint(6, 15), rng.randint(2, 4), rng.randint(3, 10)
            ans = h * e * d
            q = (f"A farm has {h} hens. Each hen lays {e} eggs per day. In {d} days, how many eggs does "
                 f"the farm collect?")
            steps = [f"Step 1: Eggs per day: {h} × {e} = {h * e}.",
                     f"Step 2: Total eggs: {h * e} × {d} = {ans}."]
        elif t == 25:
            a, b = rng.randint(20, 80), rng.randint(5, 25)
            c = rng.randint(3, min(20, a + b - 1))
            d = rng.randint(4, 20)
            ans = a + b - c + d
            q = (f"A train starts with {a} passengers. At the first stop, {b} board and {c} leave. At the second "
                 f"stop, {d} more board. How many passengers are on the train now?")
            steps = [f"Step 1: After the first stop: {a} + {b} - {c} = {a + b - c}.",
                     f"Step 2: After the second stop: {a + b - c} + {d} = {ans}."]
        elif t == 26:
            q1, p1, q2, p2 = rng.randint(2, 5), rng.randint(6, 14), rng.randint(3, 7), rng.randint(2, 6)
            cost = q1 * p1 + q2 * p2
            bill = cost + rng.randint(5, 60)
            if bill % 5:
                bill += 5 - bill % 5
            ans = bill - cost
            q = (f"{name} buys {q1} books at {p1} dollars each and {q2} pens at {p2} dollars each. {name} pays "
                 f"with a {bill}-dollar bill. How much change does {name} receive?")
            steps = [f"Step 1: Books cost: {q1} × {p1} = {q1 * p1}.",
                     f"Step 2: Pens cost: {q2} × {p2} = {q2 * p2}.",
                     f"Step 3: Total cost: {q1 * p1} + {q2 * p2} = {cost}.",
                     f"Step 4: Change: {bill} - {cost} = {ans}."]
        elif t == 27:
            trays, per, pack = rng.randint(3, 12), rng.randint(8, 20), rng.randint(4, 12)
            total = trays * per
            ans = total // pack
            rem = total % pack
            q = (f"A baker makes {trays} trays of cupcakes with {per} cupcakes on each tray. The cupcakes are "
                 f"packed into boxes of {pack}. How many full boxes can be packed?")
            steps = [f"Step 1: Total cupcakes: {trays} × {per} = {total}.",
                     f"Step 2: Full boxes: {total} ÷ {pack} = {ans} with remainder {rem}."]
        elif t == 28:
            b, l = rng.randint(4, 12), rng.randint(3, 15)
            u = rng.randint(5, b * l - 5)
            ans = b * l - u
            q = (f"A carpenter cuts {b} boards, each {l} meters long. Then {u} meters of wood are used for a "
                 f"shelf. How many meters of wood are left?")
            steps = [f"Step 1: Total wood: {b} × {l} = {b * l}.",
                     f"Step 2: Wood left: {b * l} - {u} = {ans}."]
        else:
            s, d, e = rng.randint(100, 500), rng.randint(4, 14), rng.randint(20, 200)
            ans = s * d + e
            q = (f"{name} walks {s} steps each morning. After {d} days, {name} has walked {e} more steps in "
                 f"the evening. How many steps has {name} walked in total?")
            steps = [f"Step 1: Morning steps: {s} × {d} = {s * d}.",
                     f"Step 2: Total steps: {s * d} + {e} = {ans}."]
        return q, steps, _fmt(ans), "math_word"

    # ------------------------------------------------------------ direct arithmetic
    def _direct_case(self) -> Tuple[str, str, str]:
        rng = self.rng
        t = rng.randrange(9)
        a, b, c = rng.randint(12, 95), rng.randint(3, 12), rng.randint(2, 40)
        if t == 0:
            expr, p, ans = f"{a} * {b} + {c}", a * b, a * b + c
            steps = [f"Step 1: {a} * {b} = {p}.", f"Step 2: {p} + {c} = {ans}."]
        elif t == 1:
            expr, p, ans = f"{a} + {b} * {c}", b * c, a + b * c
            steps = [f"Step 1: {b} * {c} = {p}.", f"Step 2: {a} + {p} = {ans}."]
        elif t == 2:
            a2 = rng.randint(12, 95)
            b2 = rng.randint(3, 9)
            c2 = rng.randint(2, a2 * b2 - 3)
            expr, p, ans = f"{a2} * {b2} - {c2}", a2 * b2, a2 * b2 - c2
            steps = [f"Step 1: {a2} * {b2} = {p}.", f"Step 2: {p} - {c2} = {ans}."]
        elif t == 3:
            a2, b2, c2 = rng.randint(4, 30), rng.randint(4, 30), rng.randint(3, 12)
            expr, p, ans = f"({a2} + {b2}) * {c2}", a2 + b2, (a2 + b2) * c2
            steps = [f"Step 1: {a2} + {b2} = {p}.", f"Step 2: {p} * {c2} = {ans}."]
        elif t == 4:
            a2, b2, c2, d2 = rng.randint(5, 30), rng.randint(2, 9), rng.randint(5, 30), rng.randint(2, 9)
            p1, p2 = a2 * b2, c2 * d2
            expr, ans = f"{a2} * {b2} + {c2} * {d2}", p1 + p2
            steps = [f"Step 1: {a2} * {b2} = {p1}.", f"Step 2: {c2} * {d2} = {p2}.",
                     f"Step 3: {p1} + {p2} = {ans}."]
        elif t == 5:
            a2, b2 = rng.randint(5, 30), rng.randint(2, 9)
            c2, d2 = rng.randint(3, 20), rng.randint(2, 8)
            p2 = c2 * d2
            if a2 * b2 <= p2 + 2:
                a2 = p2 // b2 + rng.randint(2, 6)
            p1, p2 = a2 * b2, c2 * d2
            expr, ans = f"{a2} * {b2} - {c2} * {d2}", p1 - p2
            steps = [f"Step 1: {a2} * {b2} = {p1}.", f"Step 2: {c2} * {d2} = {p2}.",
                     f"Step 3: {p1} - {p2} = {ans}."]
        elif t == 6:
            a2, b2, c2 = rng.randint(4, 25), rng.randint(3, 20), rng.randint(3, 10)
            expr, p, ans = f"{a2} * ({b2} + {c2})", b2 + c2, a2 * (b2 + c2)
            steps = [f"Step 1: {b2} + {c2} = {p}.", f"Step 2: {a2} * {p} = {ans}."]
        elif t == 7:
            a2, b2, d2 = rng.randint(10, 60), rng.randint(3, 15), rng.randint(2, 9)
            p1 = a2 + b2
            c2 = rng.randint(2, max(2, min(50, p1 - 3)))
            ans = p1 - c2 + d2
            expr = f"{a2} + {b2} - {c2} + {d2}"
            steps = [f"Step 1: {a2} + {b2} = {p1}.", f"Step 2: {p1} - {c2} = {p1 - c2}.",
                     f"Step 3: {p1 - c2} + {d2} = {ans}."]
        else:
            a2, b2, c2, d2 = rng.randint(3, 25), rng.randint(3, 20), rng.randint(4, 30), rng.randint(2, 9)
            p1 = a2 + b2
            p2 = c2 * d2
            ans = p1 * p2
            expr = f"({a2} + {b2}) * ({c2} * {d2})"
            steps = [f"Step 1: {a2} + {b2} = {p1}.", f"Step 2: {c2} * {d2} = {p2}.",
                     f"Step 3: {p1} * {p2} = {ans}."]
        prompt = rng.choice([f"What is {expr}?", f"Compute {expr}.", f"Evaluate {expr}.", f"Calculate {expr}."])
        response = "\n".join(steps + [f"#### {_fmt(ans)}"])
        return prompt, response, "math_direct"

    # ------------------------------------------------------------ drills / misc
    def _drill_case(self) -> Tuple[str, str, str]:
        rng = self.rng
        t = rng.randrange(12)
        if t == 0:
            a, b = rng.randint(100, 8999), rng.randint(10, 8999)
            ans = a + b
            return f"Compute {a} + {b}.", f"#### {ans}", "math_add"
        if t == 1:
            a = rng.randint(500, 9999)
            b = rng.randint(10, a - 10)
            return f"Compute {a} - {b}.", f"#### {a - b}", "math_sub"
        if t == 2:
            a, b = rng.randint(11, 99), rng.randint(3, 19)
            return f"Compute {a} * {b}.", f"{a} * {b} = {a * b}\n#### {a * b}", "math_mul"
        if t == 3:
            a, b = rng.randint(3, 19), rng.randint(6, 31)
            return f"Compute {a * b} / {a}.", f"#### {b}", "math_div"
        if t == 4:
            p = rng.choice([5, 10, 15, 20, 25, 40, 50, 60, 75])
            n = rng.choice([20, 40, 60, 80, 120, 160, 200, 240, 300, 400]) * rng.randint(1, 4)
            ans = p * n // 100
            if p * n % 100:
                n = (n // 100 + 1) * 100
                ans = p * n // 100
            return (f"What is {p}% of {n}?",
                    f"Step 1: {p}% = {p}/100.\nStep 2: {p}/100 * {n} = {ans}.\n#### {ans}", "percent")
        if t == 5:
            b = rng.choice([3, 4, 5, 6, 8, 10])
            a = rng.randint(1, b - 1)
            if math.gcd(a, b) != 1:
                a = 1
            n = b * rng.randint(4, 30)
            ans = a * (n // b)
            return (f"What is {a}/{b} of {n}?",
                    f"Step 1: {n} / {b} = {n // b}.\nStep 2: {a} * {n // b} = {ans}.\n#### {ans}", "fraction_of")
        if t == 6:
            price = rng.choice([40, 60, 80, 100, 120, 160, 200]) * rng.randint(1, 4)
            p = rng.choice([10, 20, 25, 50])
            ans = price * (100 - p) // 100
            return (f"A shirt costs {price} dollars. It is on sale for {p}% off. What is the sale price?",
                    f"Step 1: Discount: {p}% of {price} = {price * p // 100}.\n"
                    f"Step 2: Sale price: {price} - {price * p // 100} = {ans}.\n#### {ans}", "percent_word")
        if t == 7:
            avg = rng.randint(12, 60)
            while True:
                d1, d2, d3 = rng.randint(-9, 9), rng.randint(-9, 9), rng.randint(-9, 9)
                d4 = -(d1 + d2 + d3)
                if abs(d4) <= 12:
                    break
            vals = [avg + d1, avg + d2, avg + d3, avg + d4]
            rng.shuffle(vals)
            return (f"What is the average of {vals[0]}, {vals[1]}, {vals[2]}, and {vals[3]}?",
                    f"Step 1: Sum: {' + '.join(map(str, vals))} = {sum(vals)}.\n"
                    f"Step 2: Average: {sum(vals)} / 4 = {avg}.\n#### {avg}", "average")
        if t == 8:
            start = rng.randint(1, 20)
            step = rng.randint(2, 12)
            terms = [start + i * step for i in range(5)]
            ans = start + 5 * step
            return (f"What is the next number in the sequence: {', '.join(map(str, terms))}?",
                    f"Step 1: Each term increases by {step}.\nStep 2: {terms[-1]} + {step} = {ans}.\n#### {ans}",
                    "sequence")
        if t == 9:
            n = rng.randint(1000, 99999)
            unit = rng.choice([10, 100, 1000])
            ans = int(round(n / unit)) * unit
            return (f"Round {n} to the nearest {unit}.",
                    f"#### {ans}", "rounding")
        if t == 10:
            a, b = rng.randint(12, 90), rng.randint(12, 90)
            ans = math.gcd(a, b)
            return (f"Find the greatest common divisor of {a} and {b}.",
                    f"#### {ans}", "gcd")
        a, b = rng.randint(2, 25), rng.randint(2, 25)
        return (f"Compute {a} * {b} - {a}.", f"Step 1: {a} * {b} = {a * b}.\nStep 2: {a * b} - {a} = {a * b - a}.\n#### {a * b - a}",
                "math_direct")

    # ------------------------------------------------------------ public API
    def next_example(self) -> Dict[str, str]:
        for _ in range(200):
            r = self.rng.random()
            if r < 0.62:
                q, steps, ans, cat = self._word_case()
                if self.rng.random() < 0.35:
                    instruction = self.rng.choice(_WRAP_VARIANTS).format(q=q)
                else:
                    instruction = q
                response = "\n".join(steps + [f"#### {ans}"])
            elif r < 0.86:
                instruction, response, cat = self._direct_case()
            else:
                instruction, response, cat = self._drill_case()
            if self._claim(instruction):
                self.counts[cat] += 1
                self.families[cat] += 1
                return {
                    "instruction": instruction,
                    "response": response,
                    "prompt_kind": "plain",
                    "category": cat,
                    "domain": "math",
                    "source": "fresh_math_v1",
                }
        raise RuntimeError("could not generate a fresh unique math example")


def load_forbidden_prompts(root: Path, extra_files: Iterable[str] = ()) -> Set[str]:
    """Normalised prompts that must never appear in training (old SFT + fresh eval)."""
    out: Set[str] = set()
    files: List[Path] = [
        root / "data" / "sft" / "logic_calc_sft.jsonl",
        root / "data" / "sft" / "runpy_sft.jsonl",
        root / "data" / "sft" / "runpy_sft_v2.jsonl",
        root / "data" / "sft" / "search_tools_sft.jsonl",
        root / "data" / "sft" / "s10_st4_e5.jsonl",
        root / "data" / "sft" / "recovery_mix.jsonl",
        root / "data" / "sft" / "recovery_mix2.jsonl",
        root / "data" / "sft" / "gsm8k_sft.jsonl",
        root / "data" / "sft" / "gsm8k_cot_sft.jsonl",
        root / "data" / "sft" / "synth_math_sft.jsonl",
        root / "data" / "sft" / "math_mix2_sft.jsonl",
        root / "data" / "eval" / "fresh_unseen_2026-12-23.jsonl",
    ]
    for rel in extra_files:
        files.append(root / rel)
    for p in files:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for k in ("instruction", "prompt", "question"):
                    val = row.get(k)
                    if isinstance(val, str) and val.strip():
                        out.add(_norm(val))
    return out
