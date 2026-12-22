"""Safe arithmetic evaluator for the agent's CALC tool (no ``eval``)."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

MAX_EXPR_LEN = 300
MAX_TOKENS = 200
MAX_EXPONENT = 10_000
MAX_BITS = 20_000

_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|(\*\*|[+\-*/%^()]))")


class CalcError(ValueError):
    """Raised for an invalid or unsafe arithmetic expression."""


# ------------------------------------------------- boolean / truth-table mode
_BOOL_TOKEN_RE = re.compile(r"\s*(?:([A-Za-z][A-Za-z0-9_]*|\d+)|([~&|^()]))")


def _bool_tokenize(expr: str) -> List[str]:
    tokens: List[str] = []
    pos, n = 0, len(expr)
    while pos < n:
        m = _BOOL_TOKEN_RE.match(expr, pos)
        if not m:
            if expr[pos:].strip() == "":
                break
            raise CalcError(f"invalid boolean character near {expr[pos:pos + 12]!r}")
        tokens.append(m.group(1) or m.group(2))
        pos = m.end()
    if not tokens:
        raise CalcError("empty boolean expression")
    if len(tokens) > 400:
        raise CalcError("boolean expression is too long")
    return tokens


class _BoolParser:
    """Recursive-descent parser: ~ (unary) > & > ^ > |  (values 0/1)."""

    def __init__(self, tokens: List[str], env: Dict[str, int]):
        self.tokens = tokens
        self.env = env
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        t = self.peek()
        if t is None:
            raise CalcError("unexpected end of boolean expression")
        self.pos += 1
        return t

    def parse(self) -> int:
        v = self.parse_or()
        if self.pos != len(self.tokens):
            raise CalcError(f"unexpected token {self.peek()!r}")
        return v

    def parse_or(self) -> int:
        v = self.parse_xor()
        while self.peek() == "|":
            self.take()
            v = v | self.parse_xor()
        return v

    def parse_xor(self) -> int:
        v = self.parse_and()
        while self.peek() == "^":
            self.take()
            v = v ^ self.parse_and()
        return v

    def parse_and(self) -> int:
        v = self.parse_unary()
        while self.peek() == "&":
            self.take()
            v = v & self.parse_unary()
        return v

    def parse_unary(self) -> int:
        if self.peek() == "~":
            self.take()
            return 1 - self.parse_unary()
        return self.parse_atom()

    def parse_atom(self) -> int:
        tok = self.take()
        if tok == "(":
            v = self.parse_or()
            if self.take() != ")":
                raise CalcError("missing ')' in boolean expression")
            return v
        if tok in ("&", "|", "^", ")"):
            raise CalcError(f"unexpected token {tok!r}")
        if tok.isdigit():
            if tok not in ("0", "1"):
                raise CalcError("boolean constants must be 0 or 1")
            return int(tok)
        if tok in self.env:
            return self.env[tok]
        raise CalcError(f"unknown boolean variable {tok!r}")


def _parse_assignments(text: str) -> Dict[str, int]:
    env: Dict[str, int] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        if "=" not in part:
            raise CalcError(f"expected VAR=0/1 assignment, got {part!r}")
        name, val = part.split("=", 1)
        name = name.strip()
        val = val.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or val not in ("0", "1"):
            raise CalcError(f"invalid assignment {part!r}")
        env[name] = int(val)
    if not env:
        raise CalcError("boolean mode needs at least one assignment")
    return env


def evaluate_bool(arg: str) -> str:
    """``bool: A=1,B=0; expr`` -> '0'/'1'."""
    body = arg.split(":", 1)[1] if ":" in arg else arg
    if ";" not in body:
        raise CalcError("bool mode expects 'A=1,B=0; expression'")
    assigns, expr = body.split(";", 1)
    env = _parse_assignments(assigns)
    tokens = _bool_tokenize(expr)
    val = _BoolParser(tokens, env).parse()
    return "1" if val else "0"


def evaluate_table(arg: str) -> str:
    """``table: A,B; expr`` -> output bits in binary row order (00,01,10,11)."""
    body = arg.split(":", 1)[1] if ":" in arg else arg
    if ";" not in body:
        raise CalcError("table mode expects 'A,B; expression'")
    vars_part, expr = body.split(";", 1)
    variables = [v.strip() for v in vars_part.split(",") if v.strip()]
    if not (1 <= len(variables) <= 4) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", v) for v in variables):
        raise CalcError("table mode supports 1 to 4 variables")
    tokens = _bool_tokenize(expr)
    bits = []
    for value in range(1 << len(variables)):
        row = format(value, f"0{len(variables)}b")
        env = {v: int(b) for v, b in zip(variables, row)}
        bits.append(str(_BoolParser(tokens, env).parse()))
    return "".join(bits)


def _tokenize(expr: str) -> List[str]:
    if len(expr) > MAX_EXPR_LEN:
        raise CalcError("expression is too long")
    tokens: List[str] = []
    pos = 0
    n = len(expr)
    while pos < n:
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            if expr[pos:].strip() == "":
                break
            raise CalcError(f"invalid character near {expr[pos:pos + 12]!r}")
        tokens.append(m.group(1) or m.group(2))
        pos = m.end()
    if not tokens:
        raise CalcError("empty expression")
    if len(tokens) > MAX_TOKENS:
        raise CalcError("too many tokens")
    return tokens


def _check_number(value):
    if isinstance(value, int):
        if value.bit_length() > MAX_BITS:
            raise CalcError("number is too large")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise CalcError("result is not finite")
    return value


class _Parser:
    def __init__(self, tokens: List[str]):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise CalcError("unexpected end of expression")
        self.pos += 1
        return tok

    def expect(self, tok: str):
        got = self.take()
        if got != tok:
            raise CalcError(f"expected {tok!r}, got {got!r}")

    def parse(self):
        value = self.parse_expr()
        if self.pos != len(self.tokens):
            raise CalcError(f"unexpected token {self.peek()!r}")
        return value

    def parse_expr(self):
        value = self.parse_term()
        while self.peek() in ("+", "-"):
            op = self.take()
            rhs = self.parse_term()
            value = _check_number(value + rhs if op == "+" else value - rhs)
        return value

    def parse_term(self):
        value = self.parse_unary()
        while self.peek() in ("*", "/", "%"):
            op = self.take()
            rhs = self.parse_unary()
            if op == "*":
                value = _check_number(value * rhs)
            elif op == "/":
                if rhs == 0:
                    raise CalcError("division by zero")
                if isinstance(value, int) and isinstance(rhs, int) and value % rhs == 0:
                    value = value // rhs
                else:
                    value = _check_number(value / rhs)
            else:
                if rhs == 0:
                    raise CalcError("modulo by zero")
                value = _check_number(value % rhs)
        return value

    def parse_unary(self):
        if self.peek() in ("+", "-"):
            op = self.take()
            value = self.parse_unary()
            return value if op == "+" else _check_number(-value)
        return self.parse_power()

    def parse_power(self):
        base = self.parse_atom()
        if self.peek() in ("**", "^"):
            self.take()
            exp = self.parse_unary()
            if isinstance(exp, (int, float)) and abs(exp) > MAX_EXPONENT:
                raise CalcError("exponent is too large")
            try:
                value = base ** exp
            except (OverflowError, ZeroDivisionError) as exc:
                raise CalcError(str(exc)) from exc
            if isinstance(value, complex):
                raise CalcError("result is not a real number")
            return _check_number(value)
        return base

    def parse_atom(self):
        tok = self.take()
        if tok == "(":
            value = self.parse_expr()
            self.expect(")")
            return value
        if tok in ("+", "-", "*", "/", "%", "**", "^", ")"):
            raise CalcError(f"unexpected token {tok!r}")
        try:
            if "." in tok:
                return float(tok)
            return int(tok)
        except ValueError as exc:
            raise CalcError(f"invalid number {tok!r}") from exc


def evaluate_number(expr: str):
    return _Parser(_tokenize(expr)).parse()


def format_result(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return str(int(round(value)))
        return f"{value:.10g}"
    return str(value)


def evaluate(expr: str) -> str:
    """Evaluate a math expression and return a clean string result.

    Also supports two prefixed boolean modes:
      ``bool: A=1,B=0; ~A & (B | C)``  -> '0' or '1'
      ``table: A,B; ~A & B``           -> truth-table output bits in binary
                                          row order (e.g. '0100')
    """
    s = (expr or "").strip()
    low = s.lower()
    if low.startswith("bool:"):
        return evaluate_bool(s)
    if low.startswith("table:"):
        return evaluate_table(s)
    return format_result(evaluate_number(s))
