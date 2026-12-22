"""Small deterministic helper tools for the agent loop."""

from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[3]
_LOOKUP_PATH = _ROOT / "data" / "lookup.json"

_LENGTH = {
    "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
    "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
}
_MASS = {
    "mg": 0.001, "milligram": 0.001, "milligrams": 0.001,
    "g": 1.0, "gram": 1.0, "grams": 1.0,
    "kg": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0,
    "oz": 28.349523125, "ounce": 28.349523125, "ounces": 28.349523125,
    "lb": 453.59237, "lbs": 453.59237, "pound": 453.59237, "pounds": 453.59237,
}
_TIME = {
    "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
    "min": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "day": 86400.0, "days": 86400.0,
}
_VOLUME = {
    "ml": 0.001, "milliliter": 0.001, "milliliters": 0.001,
    "l": 1.0, "liter": 1.0, "liters": 1.0, "litre": 1.0, "litres": 1.0,
    "gal": 3.785411784, "gallon": 3.785411784, "gallons": 3.785411784,
    "cup": 0.2365882365, "cups": 0.2365882365,
}
_TEMPS = {"c", "celsius", "f", "fahrenheit", "k", "kelvin"}


def word_count(text: str) -> str:
    text = text.strip()
    words = text.split()
    letters = sum(ch.isalpha() for ch in text)
    vowel_list = "aeiouAEIOU"
    vowels = sum(ch in vowel_list for ch in text)
    return f"{len(words)} words, {len(text)} characters, {letters} letters, {vowels} vowels"


def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6g}"


def _temp_to_c(v: float, unit: str) -> float:
    if unit in ("c", "celsius"):
        return v
    if unit in ("f", "fahrenheit"):
        return (v - 32.0) * 5.0 / 9.0
    return v - 273.15


def _c_to_temp(c: float, unit: str) -> float:
    if unit in ("c", "celsius"):
        return c
    if unit in ("f", "fahrenheit"):
        return c * 9.0 / 5.0 + 32.0
    return c + 273.15


def unit_convert(arg: str) -> str:
    """Convert ``value from_unit to_unit`` (commas or ' to ' are optional)."""
    text = arg.strip().replace(",", " ")
    text = re.sub(r"\bto\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\binto\b", " ", text, flags=re.IGNORECASE)
    parts = text.split()
    if len(parts) != 3:
        raise ValueError("unit_convert expects: <value> <from_unit> <to_unit>")
    try:
        value = float(parts[0])
    except ValueError as exc:
        raise ValueError(f"invalid number {parts[0]!r}") from exc
    src = parts[1].lower().strip(".")
    dst = parts[2].lower().strip(".")
    if src in _TEMPS and dst in _TEMPS:
        result = _c_to_temp(_temp_to_c(value, src), dst)
        return f"{_fmt_num(value)} {parts[1]} = {_fmt_num(result)} {parts[2]}"
    for table in (_LENGTH, _MASS, _TIME, _VOLUME):
        if src in table and dst in table:
            result = value * table[src] / table[dst]
            return f"{_fmt_num(value)} {parts[1]} = {_fmt_num(result)} {parts[2]}"
    raise ValueError(f"cannot convert from {parts[1]!r} to {parts[2]!r}")


def date_info(arg: str) -> str:
    """Date facts: weekday + day-of-year for one date, or days between two."""
    parts = [p.strip() for p in arg.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("date expects YYYY-MM-DD[, YYYY-MM-DD]")
    try:
        d1 = _dt.date.fromisoformat(parts[0])
    except ValueError as exc:
        raise ValueError(f"invalid date {parts[0]!r}; use YYYY-MM-DD") from exc
    if len(parts) == 1:
        return f"{d1.isoformat()} is a {d1.strftime('%A')} (day {d1.timetuple().tm_yday} of {d1.year})."
    try:
        d2 = _dt.date.fromisoformat(parts[1])
    except ValueError as exc:
        raise ValueError(f"invalid date {parts[1]!r}; use YYYY-MM-DD") from exc
    delta = (d2 - d1).days
    return (
        f"{d1.isoformat()} ({d1.strftime('%A')}) to {d2.isoformat()} ({d2.strftime('%A')}): "
        f"{delta} days."
    )


_LOOKUP_CACHE: Optional[Dict[str, str]] = None


def _norm(text: str) -> str:
    text = text.lower().replace("'", "").replace("\u2019", "")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _load_lookup() -> Dict[str, str]:
    global _LOOKUP_CACHE
    if _LOOKUP_CACHE is None:
        try:
            with open(_LOOKUP_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            _LOOKUP_CACHE = {_norm(str(k)): str(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError):
            _LOOKUP_CACHE = {}
    return _LOOKUP_CACHE


def lookup(query: str) -> str:
    data = _load_lookup()
    if not data:
        return "Lookup table is unavailable."
    q = _norm(query)
    if not q:
        return "Lookup needs a non-empty query."
    if q in data:
        return data[q]

    def _contains(hay, needle):
        if not needle:
            return False
        n = len(needle)
        return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))

    q_tokens = q.split()
    # key phrase contained in the query (longest key first)
    hits = [k for k in data if _contains(q_tokens, k.split())]
    if hits:
        best = max(hits, key=lambda k: len(k.split()))
        return data[best]
    # query phrase contained in a key (shortest key first)
    hits = [k for k in data if _contains(k.split(), q_tokens)]
    if hits:
        best = min(hits, key=lambda k: len(k.split()))
        return f"{best}: {data[best]}"
    return f"No entry found for '{query.strip()}'. Known topics include: " + ", ".join(sorted(data)[:12])
