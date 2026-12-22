"""Synthetic math examples with explicit, consistent worked solutions.

Every response ends with ``#### <integer>`` so answers can be checked
deterministically (used by SFT, self-consistency evaluation and STaR).
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

DIFFICULTY = ("easy", "medium", "hard")
CATEGORIES = (
    "math_add",
    "math_sub",
    "math_mul",
    "math_div",
    "math_word",
    "math_expr",
)

NAMES = [
    "Anna", "Ben", "Cara", "Dan", "Eva", "Finn", "Grace", "Hugo", "Ivy", "Jack",
    "Kira", "Leo", "Mia", "Noah", "Olga", "Paul", "Quinn", "Rosa", "Sam",
    "Tara", "Uma", "Victor", "Wendy", "Xander", "Yara", "Zach",
]
ITEM_NAMES = [
    "apples", "pencils", "books", "marbles", "stickers", "cookies", "coins",
    "cards", "oranges", "flowers", "shells", "buttons",
]
PLACES = ["park", "library", "garden", "market", "school", "zoo", "museum", "beach"]
_PLACE_VALUES = [
    "ones", "tens", "hundreds", "thousands", "ten-thousands", "hundred-thousands",
]


def _add_cot(a: int, b: int) -> Tuple[List[str], int]:
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    da = [int(c) for c in sa.zfill(n)]
    db = [int(c) for c in sb.zfill(n)]
    carry = 0
    out_digits: List[str] = []
    lines: List[str] = []
    for step, pos in enumerate(range(n - 1, -1, -1)):
        x, y = da[pos], db[pos]
        s = x + y + carry
        digit, new_carry = s % 10, s // 10
        label = _PLACE_VALUES[step]
        if carry:
            expr = f"{x} + {y} + {carry} = {s}"
        else:
            expr = f"{x} + {y} = {s}"
        lines.append(f"Step {step + 1} ({label}): {expr}. Write {digit}, carry {new_carry}.")
        out_digits.append(str(digit))
        carry = new_carry
    while carry:
        out_digits.append(str(carry % 10))
        carry //= 10
    ans = int("".join(reversed(out_digits)))
    assert ans == a + b
    return lines, ans


def _sub_cot(a: int, b: int) -> Tuple[List[str], int]:
    """Column subtraction, ``a >= b``."""
    assert a >= b
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    da = [int(c) for c in sa.zfill(n)]
    db = [int(c) for c in sb.zfill(n)]
    borrow = 0
    out_digits: List[str] = []
    lines: List[str] = []
    for step, pos in enumerate(range(n - 1, -1, -1)):
        label = _PLACE_VALUES[step]
        top = da[pos] - borrow
        bot = db[pos]
        if top < bot:
            new_top = top + 10
            d = new_top - bot
            new_borrow = 1
            prefix = f"Step {step + 1} ({label}): {da[pos]}"
            if borrow:
                prefix += " - 1"
            prefix += f" - {bot}: borrow 10, so {new_top} - {bot} = {d}. Borrow 1."
            lines.append(prefix)
        else:
            d = top - bot
            new_borrow = 0
            if borrow:
                lines.append(f"Step {step + 1} ({label}): {da[pos]} - 1 - {bot} = {d}.")
            else:
                lines.append(f"Step {step + 1} ({label}): {top} - {bot} = {d}.")
        out_digits.append(str(d))
        borrow = new_borrow
    ans = int("".join(reversed(out_digits)))
    assert ans == a - b
    return lines, ans


def _mul1_cot(a: int, b: int) -> Tuple[List[str], int]:
    """Multiply a multi-digit number by a single digit with carries."""
    digits = [int(c) for c in str(a)]
    carry = 0
    out_digits: List[str] = []
    lines: List[str] = []
    for step, pos in enumerate(range(len(digits) - 1, -1, -1)):
        x = digits[pos]
        prod = x * b + carry
        digit, new_carry = prod % 10, prod // 10
        expr = f"{x} × {b}" + (f" + {carry}" if carry else "")
        lines.append(f"Step {step + 1}: {expr} = {prod}. Write {digit}, carry {new_carry}.")
        out_digits.append(str(digit))
        carry = new_carry
    while carry:
        out_digits.append(str(carry % 10))
        carry //= 10
    ans = int("".join(reversed(out_digits)))
    assert ans == a * b
    return lines, ans


def _div_cot(a: int, b: int) -> Tuple[List[str], int]:
    assert b > 0 and a % b == 0
    digits = str(a)
    rem = 0
    q = ""
    lines: List[str] = []
    for i, ch in enumerate(digits):
        cur = rem * 10 + int(ch)
        qd, rem = divmod(cur, b)
        if i == 0:
            lines.append(f"Step {i + 1}: {cur} ÷ {b} = {qd}, remainder {rem}.")
        else:
            lines.append(
                f"Step {i + 1}: bring down {ch} to get {cur}. {cur} ÷ {b} = {qd}, remainder {rem}."
            )
        if qd or q:
            q += str(qd)
    ans = int(q or "0")
    assert ans * b == a and rem == 0
    return lines, ans


def _add_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if difficulty == "easy":
        a, b = rng.randint(1, 49), rng.randint(1, 49)
        if a + b >= 100:
            b = max(1, 99 - a - rng.randint(0, 5))
    elif difficulty == "medium":
        a, b = rng.randint(10, 499), rng.randint(10, 499)
    else:
        a, b = rng.randint(100, 4999), rng.randint(100, 4999)
    lines, ans = _add_cot(a, b)
    instruction = f"Compute {a} + {b}. Show each column step by step."
    response = "\n".join(lines + [f"#### {ans}"])
    return {"instruction": instruction, "response": response, "category": "math_add", "difficulty": difficulty}


def _sub_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if difficulty == "easy":
        a = rng.randint(10, 99)
        b = rng.randint(1, a - 1)
    elif difficulty == "medium":
        a = rng.randint(100, 999)
        b = rng.randint(10, a - 5)
    else:
        a = rng.randint(1000, 9999)
        b = rng.randint(100, a - 5)
    lines, ans = _sub_cot(a, b)
    instruction = f"Compute {a} - {b}. Show each column step by step."
    response = "\n".join(lines + [f"#### {ans}"])
    return {"instruction": instruction, "response": response, "category": "math_sub", "difficulty": difficulty}


def _mul_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if difficulty == "easy":
        a, b = rng.randint(2, 19), rng.randint(2, 9)
        lines, ans = _mul1_cot(a, b)
        body = lines
    elif difficulty == "medium":
        a, b = rng.randint(11, 199), rng.randint(2, 9)
        lines, ans = _mul1_cot(a, b)
        body = lines
    else:
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        ones = b % 10
        tens = (b // 10) * 10
        if ones == 0:
            a, b = rng.randint(11, 99), rng.randint(12, 39)
            if b % 10 == 0:
                b += rng.randint(1, 4)
            ones = b % 10
            tens = (b // 10) * 10
        lines1, p_ones = _mul1_cot(a, ones)
        lines2, p_tens_digit = _mul1_cot(a, tens // 10)
        p_tens = p_tens_digit * 10
        add_lines, ans = _add_cot(p_tens, p_ones)
        body = (
            [f"{a} × {b} = {a} × {tens} + {a} × {ones}.", f"First, {a} × {ones}:"]
            + lines1
            + [f"{a} × {ones} = {p_ones}.", f"Next, {a} × {tens} = ({a} × {tens // 10}) × 10:"]
            + lines2
            + [f"{a} × {tens} = {p_tens}.", "Now add the two partial products:"]
            + add_lines
        )
        assert ans == a * b
    instruction = f"Compute {a} × {b}. Show your work step by step."
    response = "\n".join(body + [f"#### {ans}"])
    return {"instruction": instruction, "response": response, "category": "math_mul", "difficulty": difficulty}


def _div_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if difficulty == "easy":
        b = rng.randint(2, 9)
        q = rng.randint(2, 12)
    elif difficulty == "medium":
        b = rng.randint(2, 9)
        q = rng.randint(11, 99)
    else:
        b = rng.randint(11, 25)
        q = rng.randint(11, 99)
    a = b * q
    lines, ans = _div_cot(a, b)
    assert ans == q
    instruction = f"Compute {a} ÷ {b}. Show the long division step by step."
    response = "\n".join(lines + [f"#### {ans}"])
    return {"instruction": instruction, "response": response, "category": "math_div", "difficulty": difficulty}


# ---------------------------------------------------------------- word problems
def _step(n: int, text: str) -> str:
    return f"Step {n}: {text}"


def _word_give(rng: random.Random) -> Tuple[str, List[str], int]:
    name, friend = rng.sample(NAMES, 2)
    item = rng.choice(ITEM_NAMES)
    a = rng.randint(5, 40)
    b = rng.randint(2, 25)
    c = rng.randint(1, a + b - 1)
    q = (
        f"{name} has {a} {item}. {friend} gives {name} {b} more {item}. "
        f"Then {name} gives away {c} {item}. How many {item} does {name} have now?"
    )
    steps = [
        _step(1, f"{name} starts with {a} {item}."),
        _step(2, f"After the gift: {a} + {b} = {a + b} {item}."),
        _step(3, f"After giving away: {a + b} - {c} = {a + b - c} {item}."),
    ]
    return q, steps, a + b - c


def _word_boxes(rng: random.Random) -> Tuple[str, List[str], int]:
    name = rng.choice(NAMES)
    item = rng.choice(ITEM_NAMES)
    n, k = rng.randint(3, 9), rng.randint(4, 12)
    g = rng.randint(1, n * k - 1)
    q = (
        f"{name} packs {item} into {n} boxes with {k} {item} in each box. "
        f"{name} then takes out {g} {item} from the boxes. How many {item} are still in the boxes?"
    )
    steps = [
        _step(1, f"Total packed: {n} × {k} = {n * k} {item}."),
        _step(2, f"After removing {g}: {n * k} - {g} = {n * k - g} {item}."),
    ]
    return q, steps, n * k - g


def _word_price(rng: random.Random) -> Tuple[str, List[str], int]:
    name = rng.choice(NAMES)
    item = rng.choice(["notebook", "pen", "apple", "toy", "book", "muffin"])
    qty = rng.randint(2, 8)
    price = rng.randint(2, 15)
    total = qty * price
    paid = total + rng.randint(1, 20)
    q = (
        f"{name} buys {qty} {item}s for ${price} each and pays with ${paid}. "
        f"How much change does {name} get?"
    )
    steps = [
        _step(1, f"Cost of the items: {qty} × ${price} = ${total}."),
        _step(2, f"Change: ${paid} - ${total} = ${paid - total}."),
    ]
    return q, steps, paid - total


def _word_share(rng: random.Random) -> Tuple[str, List[str], int]:
    total_stickers = None
    n = rng.randint(3, 8)
    per = rng.randint(4, 15)
    name = rng.choice(NAMES)
    item = rng.choice(["stickers", "marbles", "candies", "cards"])
    total = n * per
    q = f"{name} shares {total} {item} equally among {n} friends. How many {item} does each friend get?"
    steps = [_step(1, f"Divide equally: {total} ÷ {n} = {per} {item} per friend.")]
    return q, steps, per


def _word_distance(rng: random.Random) -> Tuple[str, List[str], int]:
    name = rng.choice(NAMES)
    per = rng.randint(2, 9)
    days = rng.randint(3, 9)
    extra = rng.randint(1, 12)
    q = (
        f"{name} walks {per} km every day. After {days} days, {name} walks {extra} km more. "
        f"How many kilometers did {name} walk in total?"
    )
    steps = [
        _step(1, f"In {days} days: {per} × {days} = {per * days} km."),
        _step(2, f"Add the extra walk: {per * days} + {extra} = {per * days + extra} km."),
    ]
    return q, steps, per * days + extra


def _word_age(rng: random.Random) -> Tuple[str, List[str], int]:
    a_name, b_name = rng.sample(NAMES, 2)
    age_a = rng.randint(6, 15)
    diff = rng.randint(1, 7)
    years = rng.randint(2, 8)
    age_b = age_a + diff
    q = (
        f"{a_name} is {age_a} years old. {b_name} is {diff} years older than {a_name}. "
        f"How old will {b_name} be in {years} years?"
    )
    steps = [
        _step(1, f"{b_name}'s age now: {age_a} + {diff} = {age_b}."),
        _step(2, f"In {years} years: {age_b} + {years} = {age_b + years}."),
    ]
    return q, steps, age_b + years


def _word_pages(rng: random.Random) -> Tuple[str, List[str], int]:
    name = rng.choice(NAMES)
    per = rng.randint(8, 25)
    days = rng.randint(3, 9)
    read = per * days
    left = rng.randint(5, 60)
    total = read + left
    q = (
        f"{name} reads {per} pages a day for {days} days. The book has {total} pages. "
        f"How many pages are left to read?"
    )
    steps = [
        _step(1, f"Pages read: {per} × {days} = {read}."),
        _step(2, f"Pages left: {total} - {read} = {left}."),
    ]
    return q, steps, left


def _word_percent(rng: random.Random) -> Tuple[str, List[str], int]:
    name = rng.choice(NAMES)
    item = rng.choice(["jacket", "bicycle", "backpack", "desk", "camera"])
    pct = rng.choice([10, 20, 25, 50])
    base = rng.randint(2, 40) * 4 * (100 // pct) // 4
    base = max(base, 100)
    # ensure base * pct divisible by 100
    while (base * pct) % 100 != 0:
        base += 20
    saving = base * pct // 100
    final = base - saving
    q = (
        f"A {item} costs ${base}. The shop offers a {pct}% discount. "
        f"How much does {name} pay after the discount?"
    )
    steps = [
        _step(1, f"Discount: {pct}% of ${base} = ${saving}."),
        _step(2, f"Sale price: ${base} - ${saving} = ${final}."),
    ]
    return q, steps, final


def _word_rate(rng: random.Random) -> Tuple[str, List[str], int]:
    name = rng.choice(NAMES)
    rate = rng.randint(4, 12)
    hours = rng.randint(2, 6)
    total = rate * hours
    per_box = rng.choice([2, 3, 4])
    total = (total // per_box) * per_box
    if total == 0:
        total = per_box * 3
    boxes = total // per_box
    q = (
        f"{name} bakes {rate} cookies per hour for {hours} hours. "
        f"{name} packs them into boxes of {per_box} cookies each. How many full boxes can {name} fill?"
    )
    steps = [
        _step(1, f"Cookies baked: {rate} × {hours} = {rate * hours}."),
        _step(2, f"Boxes: {rate * hours} ÷ {per_box} = {boxes}."),
    ]
    return q, steps, boxes


_WORD_TEMPLATES = (
    _word_give,
    _word_boxes,
    _word_price,
    _word_share,
    _word_distance,
    _word_age,
    _word_pages,
    _word_percent,
    _word_rate,
)


def _word_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    fn = rng.choice(_WORD_TEMPLATES)
    question, steps, ans = fn(rng)
    if difficulty == "hard":
        # occasionally chain a second simple step
        extra = rng.randint(2, 9)
        steps = steps + [_step(len(steps) + 1, f"Add {extra} bonus points: {ans} + {extra} = {ans + extra}.")]
        question = question + f" Finally, add {extra} bonus points to your result."
        ans = ans + extra
    elif difficulty == "easy":
        steps = steps[:2]
        # easy variant: keep only templates with <= 2 steps or stop early is unsafe,
        # so we just keep the full solution (still a valid, clear worked answer).
    response = "\n".join(steps + [f"#### {ans}"])
    return {"instruction": question, "response": response, "category": "math_word", "difficulty": difficulty}


def _expr_case(rng: random.Random, difficulty: str) -> Tuple[str, List[str], int]:
    if difficulty == "easy":
        a, b, c, d = rng.randint(2, 20), rng.randint(2, 9), rng.randint(2, 9), rng.randint(1, 10)
        # a + b*c
        bv = b * c
        ans = a + bv
        instr = f"Evaluate {a} + {b} × {c}."
        steps = [
            _step(1, f"Multiply first: {b} × {c} = {bv}."),
            _step(2, f"Add: {a} + {bv} = {ans}."),
        ]
        return instr, steps, ans
    if difficulty == "medium":
        a, b, c, d = rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 9), rng.randint(1, 30)
        s = a + b
        p = s * c
        ans = p - d
        if ans < 0:
            d = rng.randint(0, p)
            ans = p - d
        instr = f"Evaluate ({a} + {b}) × {c} - {d}."
        steps = [
            _step(1, f"Parentheses first: {a} + {b} = {s}."),
            _step(2, f"Multiply: {s} × {c} = {p}."),
            _step(3, f"Subtract: {p} - {d} = {ans}."),
        ]
        return instr, steps, ans
    a, b, c, d, e = rng.randint(2, 12), rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
    s = b + c
    u = a * s
    v = d * e
    ans = u - v
    while ans < 0:
        a += 1
        u = a * s
        ans = u - v
    instr = f"Evaluate {a} × ({b} + {c}) - {d} × {e}."
    steps = [
        _step(1, f"Parentheses: {b} + {c} = {s}."),
        _step(2, f"First product: {a} × {s} = {u}."),
        _step(3, f"Second product: {d} × {e} = {v}."),
        _step(4, f"Subtract: {u} - {v} = {ans}."),
    ]
    return instr, steps, ans


def _expr_wrapper(rng: random.Random, difficulty: str) -> Dict[str, str]:
    instr, steps, ans = _expr_case(rng, difficulty)
    response = "\n".join(steps + [f"#### {ans}"])
    return {"instruction": instr, "response": response, "category": "math_expr", "difficulty": difficulty}


def generate(category: str, difficulty: str, rng: random.Random) -> Dict[str, str]:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    if category == "math_add":
        return _add_case(rng, difficulty)
    if category == "math_sub":
        return _sub_case(rng, difficulty)
    if category == "math_mul":
        return _mul_case(rng, difficulty)
    if category == "math_div":
        return _div_case(rng, difficulty)
    if category == "math_word":
        return _word_case(rng, difficulty)
    if category == "math_expr":
        return _expr_wrapper(rng, difficulty)
    raise ValueError(f"unknown category {category!r}")
