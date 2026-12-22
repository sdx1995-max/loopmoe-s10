"""Synthetic logic / discrete-reasoning examples with worked solutions."""

from __future__ import annotations

import itertools
import math
import random
from typing import Any, Dict, List, Tuple

DIFFICULTY = ("easy", "medium", "hard")
CATEGORIES = (
    "logic_truth",
    "logic_bool",
    "logic_order",
    "logic_syllogism",
    "logic_knights",
    "logic_sequence",
    "logic_prime",
    "logic_mod",
    "logic_gcd",
)

NAMES = [
    "Alice", "Bob", "Cara", "Dan", "Eve", "Finn", "Grace", "Hugo", "Ivy",
    "Jack", "Kira", "Leo", "Mia", "Noah", "Olga", "Paul", "Rosa", "Sam",
]
_BOOL_VARS = "ABCD"


# ---------------------------------------------------------------- boolean trees
def _render_tree(node: Any) -> str:
    if isinstance(node, str):
        return node
    if node[0] == "~":
        child = node[1]
        inner = _render_tree(child)
        return f"~{inner}" if isinstance(child, str) else f"~({inner})"
    op, left, right = node
    return f"({_render_tree(left)} {op} {_render_tree(right)})"


def _eval_tree(node: Any, env: Dict[str, int]) -> int:
    if isinstance(node, str):
        return env[node]
    if node[0] == "~":
        return 1 - _eval_tree(node[1], env)
    op, left, right = node
    a = _eval_tree(left, env)
    b = _eval_tree(right, env)
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    return a ^ b


def _rand_tree(rng: random.Random, vars_: str, depth: int) -> Any:
    if depth <= 0 or rng.random() < 0.22:
        return rng.choice(list(vars_))
    if rng.random() < 0.18:
        child = _rand_tree(rng, vars_, depth - 1)
        if isinstance(child, str):
            return ("~", child)
        return child
    op = rng.choice(["&", "|", "^"])
    return (op, _rand_tree(rng, vars_, depth - 1), _rand_tree(rng, vars_, depth - 1))


def _truth_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    nvars = 2 if difficulty == "easy" else (3 if difficulty == "medium" else 4)
    vars_ = _BOOL_VARS[:nvars]
    depth = 2 if nvars <= 3 else 3
    tree = _rand_tree(rng, vars_, depth)
    expr = _render_tree(tree)
    rows: List[str] = []
    bits: List[str] = []
    for value in range(1 << nvars):
        row = format(value, f"0{nvars}b")
        env = {v: int(b) for v, b in zip(vars_, row)}
        out = _eval_tree(tree, env)
        rows.append(f"{row} -> {out}")
        bits.append(str(out))
    answer = "".join(bits)
    order = ", ".join(
        format(v, f"0{nvars}b") for v in range(min(4, 1 << nvars))
    )
    instruction = (
        f"Make a truth table for F = {expr} with variables {', '.join(vars_)}. "
        f"Use rows in the order {order}, ... with 1 = true and 0 = false, "
        f"and give the output bits in that order."
    )
    response = "\n".join(
        [f"F = {expr}", "Evaluate F for every row:"] + rows + [f"Answer: {answer}"]
    )
    return {"instruction": instruction, "response": response, "category": "logic_truth", "difficulty": difficulty}


def _bool_lines(node: Any, env: Dict[str, int], lines: List[str]) -> int:
    if isinstance(node, str):
        return env[node]
    if node[0] == "~":
        child_val = _bool_lines(node[1], env, lines)
        val = 1 - child_val
        lines.append(f"{_render_tree(node)} = {val}")
        return val
    op, left, right = node
    lv = _bool_lines(left, env, lines)
    rv = _bool_lines(right, env, lines)
    val = (lv & rv) if op == "&" else ((lv | rv) if op == "|" else (lv ^ rv))
    lines.append(f"{_render_tree(node)} = {val}")
    return val


def _bool_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    nvars = 2 if difficulty == "easy" else 3
    vars_ = _BOOL_VARS[:nvars]
    depth = 2 if difficulty != "hard" else 3
    tree = _rand_tree(rng, vars_, depth)
    vals = [rng.randint(0, 1) for _ in vars_]
    env = dict(zip(vars_, vals))
    expr = _render_tree(tree)
    lines: List[str] = []
    val = _bool_lines(tree, env, lines)
    assignment = ", ".join(f"{v} = {x}" for v, x in env.items())
    instruction = f"Evaluate the Boolean expression {expr} when {assignment}."
    response = "\n".join(lines + [f"#### {val}"])
    return {"instruction": instruction, "response": response, "category": "logic_bool", "difficulty": difficulty}


# ---------------------------------------------------------------- ordering
def _order_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    n = {"easy": 3, "medium": 4, "hard": 5}[difficulty]
    names = rng.sample(NAMES, n)
    ranked = names[:]  # shortest -> tallest
    rng.shuffle(ranked)
    # Adjacent links alone determine the full order; add a couple of extra links.
    pairs = {(ranked[i], ranked[i + 1]) for i in range(n - 1)}
    for _ in range(2 if n >= 4 else 1):
        i = rng.randrange(n - 1)
        j = rng.randrange(i + 1, n)
        pairs.add((ranked[i], ranked[j]))
    statements = [f"{a} is taller than {b}." for a, b in pairs]
    rng.shuffle(statements)
    ask_tallest = rng.random() < 0.5
    if ask_tallest:
        question = "Who is the tallest?"
        ans = ranked[-1]
        tail = f"The tallest is {ans}."
    else:
        question = "List the people from shortest to tallest, separated by commas."
        ans = ", ".join(ranked)
        tail = f"From shortest to tallest: {ans}."
    instruction = " ".join(statements) + f" {question}"
    steps = [f"Read each 'taller than' link."]
    chain = " < ".join(ranked)
    steps.append(f"Build the chain from shortest to tallest: {chain} (where X < Y means X is shorter).")
    steps.append(tail)
    response = "\n".join(steps + [f"Answer: {ans}"])
    return {"instruction": instruction, "response": response, "category": "logic_order", "difficulty": difficulty}


# ---------------------------------------------------------------- syllogisms
def _abstract_names(rng: random.Random, k: int) -> List[str]:
    pool = ["Zargs", "Blints", "Crems", "Dornels", "Fellins", "Glims", "Harrowks", "Trells"]
    return rng.sample(pool, k)


def _syllogism_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    kind = rng.choice(
        ["chain", "all_no", "all_some", "fact_chain", "modus_ponens", "membership", "contra"]
    )
    n = 3 if difficulty != "hard" else 4
    classes = _abstract_names(rng, n)
    name = rng.choice(NAMES)
    if kind == "chain":
        chain = " ".join(f"All {classes[i]} are {classes[i + 1]}." for i in range(n - 1))
        q = f"{chain} Is every {classes[0]} a {classes[-1]}?"
        steps = [f"Start from {classes[0]}: every {classes[0]} is a {classes[1]}."]
        for i in range(1, n - 1):
            steps.append(
                f"Every {classes[i]} is a {classes[i + 1]}, so every {classes[0]} is a {classes[i + 1]}."
            )
        steps.append(f"Therefore every {classes[0]} is a {classes[-1]}.")
        ans = "Yes"
    elif kind == "all_no":
        x, y, z = classes[:3]
        q = f"All {x} are {y}. No {y} is a {z}. Can an {x} be a {z}?"
        steps = [
            f"Every {x} belongs to {y}.",
            f"No member of {y} is a {z}, so nothing in {y} is a {z}.",
            f"Since every {x} is in {y}, no {x} can be a {z}.",
        ]
        ans = "No"
    elif kind == "all_some":
        x, y, z = classes[:3]
        q = f"All {x} are {y}. Some {y} are {z}. Is every {x} necessarily a {z}?"
        steps = [
            f"Every {x} is a {y}.",
            f"Some {y} are {z}, but those {z} may be different {y} from the {x}.",
            f"The premises do not force every {x} to be a {z}.",
        ]
        ans = "Cannot be determined"
    elif kind == "fact_chain":
        chains = [
            ("dogs", "mammals", "animals"),
            ("robins", "birds", "animals"),
            ("apples", "fruits", "foods"),
            ("roses", "flowers", "plants"),
            ("cars", "vehicles", "machines"),
            ("squares", "rectangles", "quadrilaterals"),
        ]
        a, b, c = rng.choice(chains)
        q = f"All {a} are {b}. All {b} are {c}. Is every {a} a {c}?"
        steps = [
            f"Every {a} is a {b}.",
            f"Every {b} is a {c}.",
            f"Therefore every {a} is a {c}.",
        ]
        ans = "Yes"
    elif kind == "modus_ponens":
        variants = [
            ("If it rains, the ground gets wet.", "It is raining.", "Is the ground wet?", "Yes",
             ["The rule says rain makes the ground wet.", "It is raining, so the rule fires.", "The ground is wet."]),
            ("If it rains, the ground gets wet.", "The ground is not wet.", "Did it rain?", "No",
             ["The rule says rain makes the ground wet.", "The ground is not wet, so rain cannot have happened.", "Therefore it did not rain."]),
            ("If it rains, the ground gets wet.", "The ground is wet.", "Did it rain?", "Cannot be determined",
             ["Rain guarantees a wet ground.", "But a wet ground could have another cause, such as a sprinkler.", "So we cannot tell whether it rained."]),
            ("If a number is divisible by 6, it is divisible by 3.", "24 is divisible by 6.", "Is 24 divisible by 3?", "Yes",
             ["The rule says divisibility by 6 implies divisibility by 3.", "24 is divisible by 6, so the rule fires.", "24 is divisible by 3."]),
            ("If a number is divisible by 6, it is divisible by 3.", "25 is not divisible by 3.", "Is 25 divisible by 6?", "No",
             ["If 25 were divisible by 6, it would be divisible by 3.", "25 is not divisible by 3.", "Therefore 25 is not divisible by 6."]),
        ]
        p1, p2, q, ans, steps = rng.choice(variants)
        q = f"{p1} {p2} {q}"
    elif kind == "membership":
        x, y = classes[:2]
        mode = rng.choice(["pos", "neg_all", "no_y"])
        if mode == "pos":
            q = f"All {x} are {y}. {name} is a {x}. Is {name} a {y}?"
            steps = [f"Every {x} is a {y}.", f"{name} is a {x}, so {name} must be a {y}.", f"{name} is a {y}."]
            ans = "Yes"
        elif mode == "neg_all":
            q = f"All {x} are {y}. {name} is not a {y}. Can {name} be a {x}?"
            steps = [f"Every {x} is a {y}.", f"If {name} were a {x}, then {name} would be a {y}.", f"But {name} is not a {y}, so {name} cannot be a {x}."]
            ans = "No"
        else:
            z = classes[2]
            q = f"No {x} is a {y}. {name} is a {x}. Is {name} a {y}?"
            steps = [f"No {x} is a {y}.", f"{name} is a {x}, so {name} cannot be a {y}.", f"{name} is not a {y}."]
            ans = "No"
    else:  # contrapositive
        x, y = classes[:2]
        q = f"All {x} are {y}. {name} is not a {y}. Can {name} be an {x}?"
        steps = [f"Every {x} is a {y}.", f"If {name} were an {x}, {name} would be a {y}.", f"{name} is not a {y}, so {name} cannot be an {x}."]
        ans = "No"
    response = "\n".join(steps + [f"Answer: {ans}"])
    return {"instruction": q, "response": response, "category": "logic_syllogism", "difficulty": difficulty}


# ---------------------------------------------------------------- knights & knaves
def _stmt_text(stmt: Tuple[str, str, str, Any]) -> str:
    sp, kind, a, b = stmt
    if kind == "is_knight":
        return f"{a} is a knight."
    if kind == "is_knave":
        return f"{a} is a knave."
    return f"{a} and {b} are the same type."


def _stmt_truth(stmt: Tuple[str, str, str, Any], assign: Dict[str, int]) -> bool:
    sp, kind, a, b = stmt
    if kind == "is_knight":
        return assign[a] == 1
    if kind == "is_knave":
        return assign[a] == 0
    return assign[a] == assign[b]


def _solve_knights(statements: List[Tuple[str, str, str, Any]], names: List[str]) -> List[Dict[str, int]]:
    sols = []
    for bits in itertools.product([0, 1], repeat=len(names)):
        assign = dict(zip(names, bits))
        ok = True
        for stmt in statements:
            truth = _stmt_truth(stmt, assign)
            if truth != (assign[stmt[0]] == 1):
                ok = False
                break
        if ok:
            sols.append(assign)
    return sols


def _knights_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    n = 2 if difficulty == "easy" else 3
    names = rng.sample(NAMES, n)
    statements: List[Tuple[str, str, str, Any]] = []
    sols: List[Dict[str, int]] = []
    for _ in range(300):
        statements = []
        for sp in names:
            kind = rng.choice(["is_knight", "is_knave", "same"])
            if kind == "same":
                a, b = rng.sample(names, 2)
                statements.append((sp, "same", a, b))
            else:
                target = rng.choice(names)
                statements.append((sp, kind, target, None))
        sols = _solve_knights(statements, names)
        if len(sols) == 1:
            break
    if len(sols) != 1:
        names = ["Alice", "Bob"]
        statements = [
            ("Alice", "is_knave", "Bob", None),
            ("Bob", "same", "Alice", "Bob"),
        ]
        sols = _solve_knights(statements, names)
    sol = sols[0]
    lines = ["Let K = knight (truthful) and N = knave (always lies)."]
    for sp, kind, a, b in statements:
        lines.append(f'{sp} says: "{_stmt_text((sp, kind, a, b))}"')
    lines.append("Check every possible assignment:")
    for bits in itertools.product([0, 1], repeat=len(names)):
        assign = dict(zip(names, bits))
        parts = []
        ok = True
        for stmt in statements:
            truth = _stmt_truth(stmt, assign)
            speaker_knight = assign[stmt[0]] == 1
            matches = truth == speaker_knight
            ok = ok and matches
            role = "K" if speaker_knight else "N"
            parts.append(
                f"{stmt[0]}={role} says {str(truth).lower()} ({'ok' if matches else 'contradiction'})"
            )
        label = ", ".join(f"{nm}={'K' if assign[nm] else 'N'}" for nm in names)
        lines.append(f"- {label}: " + "; ".join(parts) + (" -> consistent." if ok else "."))
    ans = "; ".join(f"{nm} is a {'knight' if sol[nm] else 'knave'}" for nm in names) + "."
    lines.append(f"Only one assignment is consistent: {ans}")
    said = " ".join(f'{s[0]} says: "{_stmt_text(s)}"' for s in statements)
    instruction = (
        "On an island, knights always tell the truth and knaves always lie. "
        f"{said} Who is a knight and who is a knave?"
    )
    response = "\n".join(lines + [f"Answer: {ans}"])
    return {"instruction": instruction, "response": response, "category": "logic_knights", "difficulty": difficulty}


# ---------------------------------------------------------------- sequences
def _sequence_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    kind = rng.choice(["arith", "geom", "square", "fib"])
    if kind == "arith":
        a = rng.randint(1, 20)
        d = rng.randint(2, 12)
        n = 4 if difficulty == "easy" else 5
        terms = [a + i * d for i in range(n)]
        nxt = a + n * d
        steps = [
            f"Find the difference between consecutive terms: {terms[1]} - {terms[0]} = {d}.",
            f"Check: each step adds {d}.",
            f"Next term: {terms[-1]} + {d} = {nxt}.",
        ]
    elif kind == "geom":
        a = rng.randint(1, 5)
        r = rng.choice([2, 3])
        n = 4 if difficulty != "easy" else 3
        terms = [a * (r ** i) for i in range(n)]
        nxt = a * (r ** n)
        steps = [
            f"Find the ratio: {terms[1]} ÷ {terms[0]} = {r}.",
            f"Each term is multiplied by {r}.",
            f"Next term: {terms[-1]} × {r} = {nxt}.",
        ]
    elif kind == "square":
        start = rng.randint(1, 5)
        n = 4
        terms = [(start + i) ** 2 for i in range(n)]
        nxt = (start + n) ** 2
        steps = [
            f"These are perfect squares: {terms[0]} = {start}², {terms[1]} = {start + 1}², {terms[2]} = {start + 2}², {terms[3]} = {start + 3}².",
            f"Next term: {start + n}² = {nxt}.",
        ]
    else:
        a, b = rng.randint(1, 5), rng.randint(2, 8)
        terms = [a, b]
        while len(terms) < 5:
            terms.append(terms[-1] + terms[-2])
        nxt = terms[-1] + terms[-2]
        steps = [
            f"Each term is the sum of the previous two: {terms[0]} + {terms[1]} = {terms[2]}, etc.",
            f"Next term: {terms[-2]} + {terms[-1]} = {nxt}.",
        ]
    instruction = f"What is the next number in the sequence: {', '.join(map(str, terms))}?"
    response = "\n".join(steps + [f"#### {nxt}"])
    return {"instruction": instruction, "response": response, "category": "logic_sequence", "difficulty": difficulty}


# ---------------------------------------------------------------- prime / mod / gcd
def _prime_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    hi = {"easy": 60, "medium": 150, "hard": 300}[difficulty]
    n = rng.randint(10, hi)
    primes = [2, 3, 5, 7, 11, 13, 17]
    lines = [f"Check whether {n} is prime. Test primes up to sqrt({n}) ≈ {math.isqrt(n)}."]
    composite = False
    divisor = None
    for p in primes:
        if p * p > n:
            break
        rem = n % p
        lines.append(f"{n} ÷ {p} = {n // p} remainder {rem}.")
        if rem == 0 and n != p:
            composite = True
            divisor = p
            break
    if n < 2:
        ans = "composite"
    elif composite:
        lines.append(f"{n} = {divisor} × {n // divisor}, so it has a divisor other than 1 and itself.")
        ans = "composite"
    else:
        lines.append(f"No prime up to {math.isqrt(n)} divides {n}, so {n} is prime.")
        ans = "prime"
    instruction = f"Is the number {n} prime or composite? Show which divisors you test."
    response = "\n".join(lines + [f"Answer: {ans}"])
    return {"instruction": instruction, "response": response, "category": "logic_prime", "difficulty": difficulty}


def _mod_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if difficulty == "easy":
        a, b = rng.randint(10, 60), rng.randint(2, 9)
    elif difficulty == "medium":
        a, b = rng.randint(50, 400), rng.randint(3, 19)
    else:
        a, b = rng.randint(200, 5000), rng.randint(7, 45)
    q, r = divmod(a, b)
    instruction = f"What is the remainder when {a} is divided by {b}?"
    steps = [
        f"Find the largest multiple of {b} that is at most {a}: {b} × {q} = {b * q}.",
        f"Subtract: {a} - {b * q} = {r}.",
    ]
    response = "\n".join(steps + [f"#### {r}"])
    return {"instruction": instruction, "response": response, "category": "logic_mod", "difficulty": difficulty}


def _gcd_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if difficulty == "easy":
        a, b = rng.randint(6, 40), rng.randint(4, 40)
    elif difficulty == "medium":
        a, b = rng.randint(20, 200), rng.randint(20, 200)
    else:
        a, b = rng.randint(100, 2000), rng.randint(100, 2000)
    x, y = max(a, b), min(a, b)
    lines = [f"Use the Euclidean algorithm for gcd({x}, {y})."]
    while y:
        q, r = divmod(x, y)
        lines.append(f"{x} = {y} × {q} + {r}")
        x, y = y, r
    ans = x
    lines.append(f"The last nonzero remainder is {ans}.")
    instruction = f"Find the greatest common divisor of {a} and {b}."
    response = "\n".join(lines + [f"#### {ans}"])
    return {"instruction": instruction, "response": response, "category": "logic_gcd", "difficulty": difficulty}


def generate(category: str, difficulty: str, rng: random.Random) -> Dict[str, str]:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    if category == "logic_truth":
        return _truth_case(rng, difficulty)
    if category == "logic_bool":
        return _bool_case(rng, difficulty)
    if category == "logic_order":
        return _order_case(rng, difficulty)
    if category == "logic_syllogism":
        return _syllogism_case(rng, difficulty)
    if category == "logic_knights":
        return _knights_case(rng, difficulty)
    if category == "logic_sequence":
        return _sequence_case(rng, difficulty)
    if category == "logic_prime":
        return _prime_case(rng, difficulty)
    if category == "logic_mod":
        return _mod_case(rng, difficulty)
    if category == "logic_gcd":
        return _gcd_case(rng, difficulty)
    raise ValueError(f"unknown category {category!r}")
