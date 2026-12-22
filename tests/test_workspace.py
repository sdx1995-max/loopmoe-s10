"""Tests for the workspace tools: WRITE_FILE, READ_SYMBOL, REPO_MAP, RUN_TESTS."""
import os

from loopmoe.tools import TOOL_NAMES, call_tool


def test_workspace_tools_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPMOE_WORKSPACE", str(tmp_path))
    for t in ("WRITE_FILE", "READ_SYMBOL", "REPO_MAP", "RUN_TESTS"):
        assert t in TOOL_NAMES
    out = call_tool("WRITE_FILE", "pkg/mathx.py, def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n    return a + b\n\ndef mul(a, b):\n    return a * b\n")
    assert out.startswith("Wrote pkg/mathx.py"), out
    out = call_tool("WRITE_FILE", "tests/test_mathx.py, from pkg.mathx import add, mul\n\ndef test_add():\n    assert add(2, 3) == 5\n\ndef test_mul():\n    assert mul(2, 3) == 6\n")
    assert out.startswith("Wrote tests/test_mathx.py"), out
    sym = call_tool("READ_SYMBOL", "pkg/mathx.py, add")
    assert "def add(a, b):" in sym and "return a + b" in sym and "def mul" not in sym
    assert "symbol 'nope' not found" in call_tool("READ_SYMBOL", "pkg/mathx.py, nope")
    rm = call_tool("REPO_MAP", "")
    assert "pkg/mathx.py" in rm and "def add(a, b)" in rm and "def mul(a, b)" in rm and "Add two numbers" in rm
    rt = call_tool("RUN_TESTS", "")
    assert rt.startswith("PASSED"), rt
    # break a test and expect FAILED
    call_tool("WRITE_FILE", "tests/test_bad.py, def test_bad():\n    assert 1 == 2\n")
    rt2 = call_tool("RUN_TESTS", "")
    assert rt2.startswith("FAILED"), rt2


def test_workspace_path_safety(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPMOE_WORKSPACE", str(tmp_path))
    assert call_tool("WRITE_FILE", "../escape.py, x = 1").startswith("ERROR")
    assert call_tool("WRITE_FILE", "C:/Windows/evil.py, x = 1").startswith("ERROR")
    assert call_tool("WRITE_FILE", "no_comma_here").startswith("ERROR")
