"""Tests for the CALC boolean / truth-table modes used by logic_mod/bool/truth tool use."""
import random
import re

import pytest

from loopmoe.synthetic import logic_gen
from loopmoe.tools import calc
from loopmoe.tools.calc import CalcError


def test_mod_arithmetic():
    assert calc.evaluate("123 % 7") == "4"
    assert calc.evaluate("(45 % 9)") == "0"
    assert calc.evaluate("2 ** 10") == "1024"


def test_bool_mode_basics():
    assert calc.evaluate("bool: A=1,B=0; ~A & B") == "0"
    assert calc.evaluate("bool: A=0,B=1; ~A & B") == "1"
    assert calc.evaluate("bool: A=1,B=1; A ^ B") == "0"
    assert calc.evaluate("bool: A=1,B=0,C=0; (A & B) | ~C") == "1"
    assert calc.evaluate("bool: A=0,B=0,C=1; ~(A | B) & C") == "1"
    assert calc.evaluate("bool: A=1,B=1; ~(A ^ B)") == "1"
    assert calc.evaluate("bool: A=1,B=1; A & B & ~0") == "1"


def test_table_mode_basics():
    # rows 00,01,10,11
    assert calc.evaluate("table: A,B; ~A & B") == "0100"
    assert calc.evaluate("table: A,B; A ^ B") == "0110"
    assert calc.evaluate("table: A,B; A | B") == "0111"
    assert calc.evaluate("table: A; ~A") == "10"


def test_invalid_bool_inputs():
    for bad in ["bool: A=1; A &", "bool: A=2; A", "bool: ; A", "bool: A=1,B=0; Z & A",
                "table: ; A", "table: A,B; A + B"]:
        with pytest.raises(CalcError):
            calc.evaluate(bad)


def test_against_synthetic_logic_tasks():
    rng = random.Random(1234)
    n_mod = n_bool = n_truth = 0
    for i in range(90):
        cat = ["logic_mod", "logic_bool", "logic_truth"][i % 3]
        diff = ["easy", "medium", "hard"][i % 3]
        task = logic_gen.generate(cat, diff, rng)
        instr, resp = task["instruction"], task["response"]
        if cat == "logic_mod":
            m = re.search(r"remainder when (\d+) is divided by (\d+)", instr)
            a, b = int(m.group(1)), int(m.group(2))
            gold = re.search(r"####\s*(-?\d+)", resp).group(1)
            assert calc.evaluate(f"{a} % {b}") == gold
            n_mod += 1
        elif cat == "logic_bool":
            m = re.search(r"expression (.+) when ([A-Z] = [01](?:, [A-Z] = [01])*)\.", instr)
            expr, assign = m.group(1), m.group(2)
            arg = f"bool: {assign.replace(' ', '')}; {expr}"
            gold = re.search(r"####\s*([01])", resp).group(1)
            assert calc.evaluate(arg) == gold, (instr, arg, gold)
            n_bool += 1
        else:
            m = re.search(r"F = (.+) with variables ([A-D](?:, [A-D])*)\.", instr)
            expr, vars_ = m.group(1), m.group(2)
            gold = re.search(r"Answer:\s*([01]+)", resp).group(1)
            assert calc.evaluate(f"table: {vars_}; {expr}") == gold, (instr, gold)
            n_truth += 1
    assert n_mod == n_bool == n_truth == 30
