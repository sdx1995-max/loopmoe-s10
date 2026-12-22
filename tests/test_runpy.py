"""Tests for the RUN_PY sandbox tool and multi-hop agent tool loop."""
from loopmoe.agent import Agent, AgentConfig, parse_tool_call_text
from loopmoe.tools import TOOL_NAMES, call_tool


def test_runpy_basic_and_errors():
    assert "RUN_PY" in TOOL_NAMES
    assert call_tool("RUN_PY", "print(sum(x*x for x in range(1, 13)))") == "650"
    assert call_tool("RUN_PY", "print(7 // 2, 7 % 2)") == "3 1"
    assert call_tool("RUN_PY", "x = 5\nprint(x * 3)") == "15"
    out = call_tool("RUN_PY", "print(1/0)")
    assert out.startswith("ERROR: ZeroDivisionError")
    assert call_tool("RUN_PY", "import os").startswith("ERROR")
    assert call_tool("RUN_PY", "print(open('x').read())").startswith("ERROR")
    assert call_tool("RUN_PY", "print((1).__class__)").startswith("ERROR")
    assert call_tool("RUN_PY", "print(sum(x*x for x in range(1, 5))").startswith("ERROR: SyntaxError")


def test_runpy_knights_oneliner():
    code = ("print([(Alice,Bob) for Alice in (0,1) for Bob in (0,1) "
            "if ((Alice==1)==(Bob==0)) and ((Bob==1)==(Alice==Bob))])")
    out = call_tool("RUN_PY", code)
    assert out == "[(1, 0)]"


def test_runpy_helpers():
    assert call_tool("RUN_PY", "print(implies(1, 0), implies(0, 0), iff(1, 1), iff(1, 0))") == "0 1 1 0"
    assert call_tool("RUN_PY", "exact(2, lambda v: v[0] == 1 and v[1] == 0)") == "[(1, 0)]"
    out = call_tool(
        "RUN_PY",
        "solve_knights(['Alice','Bob'], ['Alice says: \"Bob is a knave.\"', "
        "'Bob says: \"Alice and Bob are the same type.\"'])",
    )
    assert out == "Alice is a knight; Bob is a knave.", out
    out2 = call_tool(
        "RUN_PY",
        "solve_knights(['Rosa','Cara'], ['Rosa says: \"Cara is a knight.\"', "
        "'Cara says: \"Rosa is a knave.\"'])",
    )
    assert "knight" in out2 or out2.startswith("[")
    # single-string form (copies the puzzle statements directly)
    out3 = call_tool(
        "RUN_PY",
        "solve_knights('Alice says: \"Bob is a knave.\" Bob says: \"Alice and Bob are the same type.\"')",
    )
    assert out3 == "Alice is a knight; Bob is a knave.", out3
    # unsafe code still blocked
    assert call_tool("RUN_PY", "import os").startswith("ERROR")
    assert call_tool("RUN_PY", "print(open('x'))").startswith("ERROR")


def test_runpy_multiline_and_math_import():
    code = "import math\ndef f(x):\n    return x * x\nassert f(3) == 9\nprint(math.sqrt(16))"
    assert call_tool("RUN_PY", code) == "4.0"
    # other imports stay forbidden
    assert call_tool("RUN_PY", "import sys").startswith("ERROR")


def test_parse_tool_call_runpy():
    p = parse_tool_call_text("TOOL: RUN_PY(print(sum(range(10))))")
    assert p is not None and p[0] == "RUN_PY" and p[1] == "print(sum(range(10)))"
    p2 = parse_tool_call_text("TOOL: CALC(table: A,B; ~A & B)")
    assert p2 is not None and p2[0] == "CALC" and p2[1] == "table: A,B; ~A & B"
