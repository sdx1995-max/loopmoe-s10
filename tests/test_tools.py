import pytest

from loopmoe.tools import calc
from loopmoe.tools.calc import CalcError, evaluate
from loopmoe.tools.texttools import date_info, lookup, unit_convert, word_count
from loopmoe.tools import call_tool


def test_calc_basic_ops():
    assert evaluate("1 + 2 * 3") == "7"
    assert evaluate("(1 + 2) * 3") == "9"
    assert evaluate("10 - 4 - 3") == "3"
    assert evaluate("7 / 2") == "3.5"
    assert evaluate("8 / 2") == "4"
    assert evaluate("2 ** 10") == "1024"
    assert evaluate("2 ^ 5") == "32"
    assert evaluate("17 % 5") == "2"
    assert evaluate("-3 + 5") == "2"
    assert evaluate("47 + 38") == "85"
    assert evaluate("  ( 12 + 8 ) / 4 ") == "5"
    assert evaluate("2 ** -1") == "0.5"


def test_calc_errors():
    for bad in ["", "1 +", "2 / 0", "abc", "1 +* 2", "2 ** 100000", "(", "1 2"]:
        with pytest.raises(CalcError):
            evaluate(bad)
    with pytest.raises(CalcError):
        evaluate("9" * 301)


def test_call_tool_dispatch():
    assert call_tool("CALC", "47 + 38") == "85"
    assert call_tool("calc", "(3+4)*5") == "35"
    assert "5 words" in call_tool("word_count", "one two three four five")
    assert call_tool("unit_convert", "10 km to m") == "10 km = 10000 m"
    assert "13 days" in call_tool("date", "2026-12-19, 2027-01-01")
    assert "299,792,458" in call_tool("lookup", "speed of light")
    assert "unknown tool" in call_tool("NOPE", "x")


def test_unit_convert():
    assert unit_convert("1 km, m") == "1 km = 1000 m"
    assert unit_convert("100 cm to m") == "100 cm = 1 m"
    assert unit_convert("2 kg to lb").startswith("2 kg = 4.4092")
    assert "212" in unit_convert("100 c to f")
    assert "32" in unit_convert("0 c to f")
    assert "273.15" in unit_convert("0 c to k")
    with pytest.raises(ValueError):
        unit_convert("1 km")


def test_date_info():
    assert "Saturday" in date_info("2026-12-19")
    assert "day 353" in date_info("2026-12-19")
    assert "0 days" in date_info("2026-12-19, 2026-12-19")
    with pytest.raises(ValueError):
        date_info("not-a-date")


def test_word_count_and_lookup():
    assert word_count("Hello world") == "2 words, 11 characters, 10 letters, 3 vowels"
    assert "2.71828" in lookup("what is euler's number")
    assert "No entry found" in lookup("zzzz-unlikely-topic-999")
