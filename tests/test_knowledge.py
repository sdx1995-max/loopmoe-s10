"""Tests for the offline knowledge layer and the 5 search_* agent tools."""
import sqlite3

import pytest

from loopmoe import knowledge as K
from loopmoe.agent import detect_tool_intent
from loopmoe.tools import TOOL_NAMES, call_tool


def _make_db(path):
    con = K.open_db(path, create=True)
    docs = [
        ("docs", "Anarchism", "Anarchism is a political philosophy and movement skeptical of authority. "
                             "It emerged in the late 19th century and is associated with the labor movement."),
        ("docs", "Photosynthesis", "Photosynthesis is the process by which plants convert sunlight, water and "
                                   "carbon dioxide into glucose and oxygen inside chloroplasts."),
        ("docs", "Python list", "The Python list type is a mutable sequence. Use list.append to add items; "
                                "lists are indexed from zero and support slicing."),
        ("docs_el", "Αθήνα", "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας και έχει πολλά αρχαία μνημεία."),
    ]
    for i, (tbl, title, content) in enumerate(docs, 1):
        if tbl == "docs_el":
            title, content = K.strip_diacritics(title), K.strip_diacritics(content)
        z = K.compress_doc(title, content)
        con.execute("INSERT INTO docstore(id, z) VALUES (?,?)", (i, z))
        con.execute(f"INSERT INTO {tbl}(rowid, title, content) VALUES (?,?,?)", (i, title, content))
    con.execute("INSERT INTO files(source, path, base_rowid, n_docs, tbl) VALUES ('test','t/0',1,4,'docs')")
    con.commit()
    con.close()


def test_compress_roundtrip():
    z = K.compress_doc("Title", "some content")
    assert K._udf_get(z, 0) == "Title"
    assert K._udf_get(z, 1) == "some content"


def test_search_english_and_greek(tmp_path):
    db = tmp_path / "wiki.sqlite"
    _make_db(db)
    hits = K.search_db(db, "what is photosynthesis", k=3)
    assert hits and hits[0]["title"] == "Photosynthesis"
    assert "[photosynthesis]" in hits[0]["snippet"].lower()
    assert hits[0]["source"] == "test"
    # Greek query hits docs_el (accent-insensitive, accent-folded stored text)
    hits_el = K.search_db(db, "πρωτευουσα Ελλαδας", k=3)
    assert hits_el and hits_el[0]["title"] == "Αθηνα"
    # FTS operators / punctuation in the query are sanitized, never a syntax error
    for q in ['photosynthesis" OR "x', "photosynthesis*", "NEAR(a b)", "((((", "a AND OR"]:
        K.search_db(db, q, k=3)


def test_search_group_tool_roundtrip(tmp_path, monkeypatch):
    _make_db(tmp_path / "wiki.sqlite")
    monkeypatch.setattr(K, "DB_DIR", tmp_path)
    monkeypatch.setattr(K, "KNOWLEDGE_ROOT", tmp_path)
    assert "search_wiki" in TOOL_NAMES
    out = call_tool("search_wiki", "mutable python list")
    assert "Python list" in out and "1." in out
    # missing group -> readable error, not exception
    err = call_tool("search_books", "anything")
    assert err.startswith("ERROR")
    # empty query
    assert call_tool("search_wiki", "   ").startswith("ERROR")


def test_format_hits_bounds():
    hits = [{"title": "T", "snippet": "x" * 1000, "source": "s", "score": 1.0} for _ in range(10)]
    txt = K.format_hits("wiki", "q", hits, max_chars=500)
    assert len(txt) < 800 and txt.startswith("1. [s] T")


def test_tokenize_drops_stopwords_and_dupes():
    toks = K.tokenize_query("What is the capital of the capital city?")
    assert "the" not in toks and "is" not in toks and "what" not in toks
    assert toks.count("capital") == 1
    assert K.build_match_expr(toks) == " AND ".join(toks)


def test_detect_tool_intent_search():
    assert detect_tool_intent("search_wiki(quantum entanglement)") == ("search_wiki", "quantum entanglement")
    assert detect_tool_intent("search_code(binary search in python)") == ("search_code", "binary search in python")
    assert detect_tool_intent("Search Wikipedia for the Battle of Marathon") == ("search_wiki", "the Battle of Marathon")
    assert detect_tool_intent("Search books for Moby Dick") == ("search_books", "Moby Dick")
    assert detect_tool_intent("Look up photosynthesis in science") == ("search_science", "photosynthesis")
    assert detect_tool_intent("Search general QA for why is the sky blue") == ("search_general_qa", "why is the sky blue")
    # existing behaviours unchanged
    assert detect_tool_intent("What is the speed of light?") == ("lookup", "speed of light")
    assert detect_tool_intent("Look up boiling point of water.") == ("lookup", "boiling point of water")
    assert detect_tool_intent("Write a short story about a brave mouse.") is None
