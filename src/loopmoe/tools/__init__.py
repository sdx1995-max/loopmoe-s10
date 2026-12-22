"""Agent tool registry: CALC plus word_count, unit_convert, date, lookup."""

from __future__ import annotations

from typing import Callable, Dict

from . import calc, notes, runpy, texttools, workspace

TOOL_NAMES = (
    "CALC", "RUN_PY", "NOTE", "word_count", "unit_convert", "date", "lookup",
    "search_wiki", "search_code", "search_science", "search_books", "search_general_qa",
    "WRITE_FILE", "READ_SYMBOL", "REPO_MAP", "RUN_TESTS",
)

TOOL_DESCRIPTIONS = {
    "WRITE_FILE": "WRITE_FILE(path, code): create/overwrite a file in the project workspace.",
    "READ_SYMBOL": "READ_SYMBOL(path, name): read only the named function/class source from a workspace file.",
    "REPO_MAP": "REPO_MAP(): AST scan of the workspace: files, classes, function signatures, docstrings.",
    "RUN_TESTS": "RUN_TESTS(): run pytest on the whole workspace and return the summary.",
    "CALC": "CALC(expression): evaluate an arithmetic expression, e.g. CALC(47 + 38 * 2). Supports + - * / % ** ( ) and decimals, plus boolean/truth-table modes: CALC(bool: A=1,B=0; ~A & B) and CALC(table: A,B; ~A & B).",
    "RUN_PY": "RUN_PY(code): execute one line of Python in a sandbox (e.g. RUN_PY(print(sum(range(10))))). Helpers: solve_knights(text), exact(k, cond), implies(a,b), iff(a,b).",
    "NOTE": "NOTE(key, value): store a verified fact in the session scratchpad for later hops.",
    "word_count": "word_count(text): count words, characters, letters and vowels in text.",
    "unit_convert": "unit_convert(value from_unit to_unit): convert length, mass, time, volume or temperature units.",
    "date": "date(YYYY-MM-DD[, YYYY-MM-DD]): weekday of a date or days between two dates.",
    "lookup": "lookup(topic): look up a fact in the local knowledge table (e.g. lookup(speed of light)).",
    "search_wiki": "search_wiki(query): search the offline Wikipedia (EN/EL), Wikivoyage and WikiHow knowledge base.",
    "search_code": "search_code(query): search StackOverflow Q&A, ArchWiki and Linux man pages.",
    "search_science": "search_science(query): search FineWeb-Edu, Cosmopedia textbooks, arXiv and PubMed abstracts.",
    "search_books": "search_books(query): search Project Gutenberg books, OpenStax textbooks, SEP and LibreTexts.",
    "search_general_qa": "search_general_qa(query): search ELI5, StackExchange sites and Natural Questions.",
}


def _call_calc(arg: str) -> str:
    return calc.evaluate(arg)


def _call_search(group: str):
    def _fn(query: str) -> str:
        from .. import knowledge
        return knowledge.search_tool(group, query)
    return _fn


def _lookup(name: str) -> Callable[[str], str]:
    return {
        "CALC": _call_calc,
        "RUN_PY": runpy.run_py,
        "NOTE": notes.note_tool,
        "WRITE_FILE": workspace.write_file,
        "READ_SYMBOL": workspace.read_symbol,
        "REPO_MAP": workspace.repo_map,
        "RUN_TESTS": workspace.run_tests,
        "word_count": texttools.word_count,
        "unit_convert": texttools.unit_convert,
        "date": texttools.date_info,
        "lookup": texttools.lookup,
        "search_wiki": _call_search("wiki"),
        "search_code": _call_search("code"),
        "search_science": _call_search("science"),
        "search_books": _call_search("books"),
        "search_general_qa": _call_search("general_qa"),
    }[name]


def call_tool(name: str, arg: str) -> str:
    """Run one tool, returning its output or a readable error string."""
    key = name.strip()
    canonical: Dict[str, str] = {n.upper(): n for n in TOOL_NAMES}
    tool = canonical.get(key.upper())
    if key in TOOL_NAMES:
        tool = key
    if tool is None:
        return f"ERROR: unknown tool '{name}'. Available: {', '.join(TOOL_NAMES)}"
    arg = (arg or "").strip()
    if tool == "CALC" and len(arg) >= 2 and arg[0] == "(" and arg[-1] == ")":
        # tolerate CALC((...)) wrapping from loosely parsed model output
        inner = arg[1:-1].strip()
        if inner:
            arg = inner
    try:
        out = _lookup(tool)(arg)
    except Exception as exc:  # noqa: BLE001 - tools report errors as text
        return f"ERROR: {exc}"
    return str(out)
