"""Deterministic symbolic solvers for well-structured tasks.

Used by the Dispatcher as a tool-layer handler: when a request is a complete
symbolic task (a boolean expression, an arithmetic expression ending in '=',
a three-object ordering puzzle, or an object-counting question), the system
can solve it exactly instead of asking the 144M model to generate code.
The model remains the handler for open-ended reasoning.

Public API:
  detect_symbolic(text) -> Optional[str]     # reason tag or None
  solve_symbolic(text)  -> Optional[tuple[str, str]]  # (reason, answer)
"""
from __future__ import annotations

import itertools
import re
from typing import Dict, List, Optional, Tuple

from . import runpy

# --------------------------------------------------------------- expressions
_BOOL_WORDS = {"True", "False", "and", "or", "not"}


def _boolean_expr(text: str) -> Optional[str]:
    s = " ".join(str(text or "").split())
    if not re.search(r"\bis$", s):
        return None
    expr = s[:-2].strip()
    if not expr or not re.fullmatch(r"[\s()A-Za-z]+", expr):
        return None
    tokens = re.findall(r"[A-Za-z]+", expr)
    if not tokens or any(t not in _BOOL_WORDS for t in tokens):
        return None
    if not any(t in ("True", "False") for t in tokens):
        return None
    return expr


def solve_boolean_expr(text: str) -> Optional[str]:
    expr = _boolean_expr(text)
    if expr is None:
        return None
    out = runpy.run_py(f"print({expr})")
    return out if out in ("True", "False") else None


def _arith_expr(text: str) -> Optional[str]:
    s = " ".join(str(text or "").split())
    if not s.endswith("="):
        return None
    expr = s[:-1].strip()
    if not expr or not re.fullmatch(r"[\d\s+\-*/%().]+", expr):
        return None
    if not re.search(r"\d", expr):
        return None
    if not re.search(r"[+\-*/%]", expr):
        return None
    return expr


def solve_arith_eq(text: str) -> Optional[str]:
    expr = _arith_expr(text)
    if expr is None:
        return None
    out = runpy.run_py(f"print({expr})")
    if out.startswith("ERROR"):
        return None
    return out.strip()


# --------------------------------------------------------- logical deduction
def _clean_item(raw: str) -> str:
    x = re.sub(r"^(?:a|an|the)\s+", "", raw.strip(), flags=re.I).strip()
    return x.strip(" .")


def _find_item(sentence: str, items: List[str]) -> List[str]:
    low = sentence.lower()
    found = [it for it in items if it.lower() in low]
    # longest first so 'blue book' wins over 'book'
    found.sort(key=len, reverse=True)
    # drop items that are substrings of another matched item
    out: List[str] = []
    for it in found:
        if not any(it.lower() != o.lower() and it.lower() in o.lower() for o in found):
            out.append(it)
    return out


def _predicate_true(pred: str, item: str, order: List[str]) -> bool:
    p = " ".join(pred.lower().split())
    idx = order.index(item)
    if "second from the left" in p:
        return idx == 1
    if "second-most expensive" in p:
        return idx == 1
    if "second-newest" in p:
        return idx == 1
    if "rightmost" in p:
        return idx == 2
    if "leftmost" in p:
        return idx == 0
    if "most expensive" in p:
        return idx == 2
    if "cheapest" in p:
        return idx == 0
    if "newest" in p:
        return idx == 2
    if "oldest" in p:
        return idx == 0
    if "finished first" in p:
        return idx == 0
    if "finished second" in p:
        return idx == 1
    if "finished last" in p:
        return idx == 2
    return False


def solve_logical_deduction(text: str) -> Optional[str]:
    s = str(text or "")
    if "Options:" not in s or "three " not in s.lower():
        return None
    head, opts_part = s.split("Options:", 1)
    m = re.search(r"three [^.:]+:\s*([^.]+)\.", head)
    if not m:
        return None
    raw = m.group(1).strip()
    raw = raw.replace(", and ", ", ").replace(" and ", ", ")
    items = [_clean_item(p) for p in raw.split(",")]
    items = [i for i in items if i]
    if len(items) != 3 or len({i.lower() for i in items}) != 3:
        return None
    cons: List[Tuple[str, str, Optional[str]]] = []
    # sentences after the object-list sentence (split on sentence boundaries)
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", head) if x.strip()]
    rel_patterns = [
        (r"^(.+?)\s+(?:is|are)\s+to the right of\s+(.+?)$", "gt"),
        (r"^(.+?)\s+(?:is|are)\s+to the left of\s+(.+?)$", "lt"),
        (r"^(.+?)\s+(?:is|are)\s+newer than\s+(.+?)$", "gt"),
        (r"^(.+?)\s+(?:is|are)\s+older than\s+(.+?)$", "lt"),
        (r"^(.+?)\s+(?:is|are)\s+more expensive than\s+(.+?)$", "gt"),
        (r"^(.+?)\s+(?:is|are)\s+less expensive than\s+(.+?)$", "lt"),
        (r"^(.+?)\s+finished above\s+(.+?)$", "lt"),
        (r"^(.+?)\s+finished below\s+(.+?)$", "gt"),
    ]
    for sent in sents:
        low = sent.lower()
        if "three " in low and ":" in sent:
            continue
        sent_clean = sent.rstrip(". ")
        pair_cons = None
        for pat, rel in rel_patterns:
            mm = re.match(pat, sent_clean, flags=re.I)
            if mm:
                left = _find_item(mm.group(1), items)
                right = _find_item(mm.group(2), items)
                if left and right:
                    pair_cons = (rel, left[0], right[0])
                break
        if pair_cons is not None:
            cons.append(pair_cons)
            continue
        hits = _find_item(sent, items)
        if not hits:
            continue
        # unary positions
        if "second from the left" in low:
            cons.append(("eq1", hits[0], None))
        elif "second-most expensive" in low:
            cons.append(("eq1", hits[0], None))
        elif "second-newest" in low:
            cons.append(("eq1", hits[0], None))
        elif "rightmost" in low:
            cons.append(("eq2", hits[0], None))
        elif "leftmost" in low:
            cons.append(("eq0", hits[0], None))
        elif "most expensive" in low:
            cons.append(("eq2", hits[0], None))
        elif "cheapest" in low:
            cons.append(("eq0", hits[0], None))
        elif "newest" in low:
            cons.append(("eq2", hits[0], None))
        elif "oldest" in low:
            cons.append(("eq0", hits[0], None))
        elif "finished first" in low:
            cons.append(("eq0", hits[0], None))
        elif "finished second" in low:
            cons.append(("eq1", hits[0], None))
        elif "finished last" in low:
            cons.append(("eq2", hits[0], None))
    if not cons:
        return None
    valid: List[List[str]] = []
    for perm in itertools.permutations(items):
        order = list(perm)
        ok = True
        for rel, a, b in cons:
            ia = order.index(a)
            if rel == "gt":
                ok = ia > order.index(b) if b is not None else False
            elif rel == "lt":
                ok = ia < order.index(b) if b is not None else False
            elif rel == "eq0":
                ok = ia == 0
            elif rel == "eq1":
                ok = ia == 1
            elif rel == "eq2":
                ok = ia == 2
            if not ok:
                break
        if ok:
            valid.append(order)
    if len(valid) != 1:
        return None
    order = valid[0]
    # evaluate options (work whether options are newline- or space-separated)
    chunks = re.split(r"(?=\([A-Ea-e]\)\s)", opts_part.strip())
    true_letters: List[str] = []
    for ln in chunks:
        ln = ln.strip()
        mm = re.match(r"^\(([A-Ea-e])\)\s*(.+?)\.?\s*$", ln)
        if not mm:
            continue
        letter, body = mm.group(1).upper(), mm.group(2)
        hits = _find_item(body, items)
        if not hits:
            continue
        if _predicate_true(body, hits[0], order):
            true_letters.append(letter)
    if len(true_letters) == 1:
        return f"({true_letters[0]})"
    return None


# ----------------------------------------------------------- object counting
_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

_IRREGULAR = {
    "blackberries": "blackberry", "strawberries": "strawberry", "raspberries": "raspberry",
    "mice": "mouse", "potatoes": "potato", "peaches": "peach", "couches": "couch",
    "lettuce heads": "lettuce head", "heads of broccoli": "head of broccoli",
    "stalks of celery": "stalk of celery",
}

_CATEGORIES: Dict[str, set] = {
    "fruits": {"apple", "banana", "blackberry", "grape", "nectarine", "orange", "peach",
               "plum", "raspberry", "strawberry"},
    "vegetables": {"cabbage", "carrot", "cauliflower", "garlic", "lettuce head",
                   "head of broccoli", "onion", "potato", "stalk of celery", "yam"},
    "musical instruments": {"accordion", "clarinet", "drum", "flute", "piano", "trombone",
                            "trumpet", "violin"},
    "animals": {"bear", "cat", "chicken", "cow", "dog", "donkey", "duck", "fish", "frog",
                "goat", "mouse", "pig", "rabbit", "snail", "snake"},
}


def _singular(item: str) -> str:
    x = item.lower().strip()
    if x in _IRREGULAR:
        return _IRREGULAR[x]
    if x.endswith("ies") and len(x) > 4:
        return x[:-3] + "y"
    if x.endswith("s") and not x.endswith("ss") and x not in ("fish",):
        return x[:-1]
    return x


def solve_object_counting(text: str) -> Optional[str]:
    s = " ".join(str(text or "").split())
    m = re.search(r"^I have (.+?)\.\s*How many (.+?) do I have\?", s)
    if not m:
        return None
    body, category = m.group(1), m.group(2).strip().lower()
    if category not in _CATEGORIES and category != "objects":
        return None
    body = re.sub(r"\s+and\s+", ", ", body)
    total = 0
    for part in body.split(","):
        part = part.strip().rstrip(".")
        if not part:
            continue
        mm = re.match(r"^([A-Za-z]+|\d+)\s+(.+)$", part)
        if not mm:
            return None
        w, item = mm.group(1).lower(), mm.group(2)
        count = int(w) if w.isdigit() else _NUM_WORDS.get(w)
        if count is None:
            return None
        if category == "objects":
            total += count
            continue
        sing = _singular(item)
        if sing in _CATEGORIES[category]:
            total += count
    return str(total)


# ------------------------------------------------------------------- facade
def detect_symbolic(text: str) -> Optional[str]:
    if _boolean_expr(text) is not None:
        return "symbolic_boolean"
    if _arith_expr(text) is not None:
        return "symbolic_arith"
    s = " ".join(str(text or "").split())
    if s.startswith("I have ") and "How many " in s and s.endswith("?"):
        return "object_counting"
    if "Options:" in s and re.search(r"three [^:]+:", s, flags=re.I) and "arranged in a fixed order" in s:
        return "logical_deduction"
    return None


def solve_symbolic(text: str) -> Optional[Tuple[str, str]]:
    reason = detect_symbolic(text)
    if reason == "symbolic_boolean":
        ans = solve_boolean_expr(text)
        return (reason, ans) if ans is not None else None
    if reason == "symbolic_arith":
        ans = solve_arith_eq(text)
        return (reason, ans) if ans is not None else None
    if reason == "object_counting":
        ans = solve_object_counting(text)
        return (reason, ans) if ans is not None else None
    if reason == "logical_deduction":
        ans = solve_logical_deduction(text)
        return (reason, ans) if ans is not None else None
    return None
