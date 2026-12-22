"""Offline knowledge bases: zstd docstore + external-content FTS5 (detail=column).

Each group lives in ``F:/knowledge/db/<group>.sqlite``:

* ``docstore(id INTEGER PRIMARY KEY, z BLOB)`` — zstd-compressed
  ``title + b"\\x00" + content`` (UTF-8).
* ``files(id, source, path, base_rowid, n_docs, tbl)`` — provenance per raw file.
* view ``docs_ext`` / ``docs_el_ext`` (rowid, title, content) via the ``kdb_get``
  UDF so FTS5 external content reads decompress on demand.
* FTS5 tables ``docs`` (Porter unicode61, English) and ``docs_el`` (unicode61
  remove_diacritics 2, Greek) with ``content='...'``, ``detail=column``.

Measured properties (SQLite 3.47.1): bm25() equals the detail=full baseline
exactly, snippet() works through the view; phrase/NEAR queries are not
supported with detail=column (queries are sanitised to single tokens + AND/OR).
"""
from __future__ import annotations

import functools
import json
import os
import re
import sqlite3
import unicodedata
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import zstandard as _zstd
    _ZSTD_C = _zstd.ZstdCompressor(level=10)
    _ZSTD_D = _zstd.ZstdDecompressor()
except Exception:  # pragma: no cover - only when zstandard is missing
    _zstd = None
    _ZSTD_D = None

KNOWLEDGE_ROOT = Path(os.environ.get("LOOPMOE_KNOWLEDGE_DIR", "F:/knowledge"))
RAW_DIR = KNOWLEDGE_ROOT / "raw"
DB_DIR = KNOWLEDGE_ROOT / "db"
PLAN_PATH = KNOWLEDGE_ROOT / "plan.json"

GROUPS = ("wiki", "code", "science", "books", "general_qa")
GROUP_DESCRIPTIONS = {
    "wiki": "Wikipedia (EN + EL + Simple), Wikivoyage, WikiHow how-to guides.",
    "code": "StackOverflow Q&A, ArchWiki, Linux man pages.",
    "science": "FineWeb-Edu, Cosmopedia textbooks, arXiv abstracts, PubMed abstracts.",
    "books": "Project Gutenberg books, OpenStax textbooks, Stanford Encyclopedia of Philosophy, LibreTexts.",
    "general_qa": "ELI5, StackExchange (history, cooking, physics, math, money, law, english, scifi), Natural Questions.",
}

# ----------------------------------------------------------------- comp/frames
def strip_diacritics(s: str) -> str:
    """Accent-fold + final-sigma fold.  SQLite's unicode61 does NOT fold Greek
    tonos, so Greek text is stored/queried in accent-folded form."""
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s).replace("ς", "σ")


def compress_doc(title: str, content: str) -> bytes:
    raw = (title or "").replace("\x00", " ").encode("utf-8", "ignore") + b"\x00" + (content or "").replace("\x00", " ").encode("utf-8", "ignore")
    if _ZSTD_C is not None:
        return _ZSTD_C.compress(raw)
    return b"Z" + zlib.compress(raw, 9)


def _raw_decompress(blob: bytes) -> bytes:
    if isinstance(blob, memoryview):
        blob = bytes(blob)
    if blob[:1] == b"Z" and _zstd is not None:
        return zlib.decompress(blob[1:])
    if blob[:1] != b"Z" and _zstd is not None:
        return _ZSTD_D.decompress(blob)
    return zlib.decompress(blob[1:] if blob[:1] == b"Z" else blob)


@functools.lru_cache(maxsize=512)
def _decode_blob(blob: bytes) -> Tuple[str, str]:
    raw = _raw_decompress(blob)
    t, _, c = raw.partition(b"\x00")
    return (t.decode("utf-8", "replace"), c.decode("utf-8", "replace"))


def _udf_get(blob, idx):
    if blob is None:
        return None
    try:
        t, c = _decode_blob(bytes(blob))
        return t if int(idx) == 0 else c
    except Exception:
        return ""


def open_db(path: Path | str, create: bool = False) -> sqlite3.Connection:
    path = Path(path)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not path.exists()
        con = sqlite3.connect(str(path))
        if fresh:
            con.execute("PRAGMA page_size=8192")
            con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA temp_store=MEMORY")
        con.execute("PRAGMA cache_size=-200000")
        _ensure_schema(con)
    else:
        if not path.exists():
            raise FileNotFoundError(f"knowledge DB not found: {path}")
        con = sqlite3.connect(str(path))
    con.create_function("kdb_get", 2, _udf_get)
    return con


def _create_fts(con: sqlite3.Connection, tbl: str, tokenizer: str) -> None:
    con.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {tbl} USING fts5("
        f"title, content, content='{tbl}_ext', content_rowid='rowid', "
        f"tokenize='{tokenizer}', detail=column)"
    )


def _ensure_schema(con: sqlite3.Connection) -> None:
    con.execute("CREATE TABLE IF NOT EXISTS docstore(id INTEGER PRIMARY KEY, z BLOB NOT NULL)")
    con.execute(
        "CREATE TABLE IF NOT EXISTS files("
        "id INTEGER PRIMARY KEY, source TEXT, path TEXT, base_rowid INTEGER, n_docs INTEGER, tbl TEXT)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS progress("
        "path TEXT PRIMARY KEY, source TEXT, base_rowid INTEGER, docs_done INTEGER, tbl TEXT)"
    )
    for tbl, tok in (("docs", "porter unicode61"), ("docs_el", "unicode61 remove_diacritics 2")):
        con.execute(
            f"CREATE VIEW IF NOT EXISTS {tbl}_ext AS SELECT id AS rowid, "
            f"kdb_get(z, 0) AS title, kdb_get(z, 1) AS content FROM docstore"
        )
        _create_fts(con, tbl, tok)


# ------------------------------------------------------------------ query side
_STOP = {
    # English
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or", "is", "are", "was", "were",
    "be", "been", "it", "its", "this", "that", "these", "those", "with", "as", "by", "from", "what",
    "which", "who", "whom", "how", "why", "when", "where", "do", "does", "did", "can", "could",
    "should", "would", "i", "you", "he", "she", "we", "they", "me", "my", "your", "his", "her",
    # Greek
    "ο", "η", "το", "οι", "τα", "του", "της", "των", "τον", "την", "και", "ή", "σε", "με", "για",
    "από", "που", "τι", "ποιος", "ποια", "ποιο", "πώς", "πως", "γιατί", "γιατι", "είναι", "ειναι",
    "να", "θα", "δεν", "μια", "ένα", "ενα", "ένας", "ενας",
}
_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")


def tokenize_query(query: str) -> List[str]:
    raw = re.findall(r"[^\W_]+", strip_diacritics(str(query)).lower(), flags=re.UNICODE)
    toks = [t for t in raw if len(t) >= 2 and t not in _STOP]
    if not toks:
        toks = [t for t in raw if t]
    seen = set()
    out = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:16]


def build_match_expr(tokens: List[str], op: str = "AND") -> Optional[str]:
    toks = [t for t in tokens if re.fullmatch(r"[^\W_]+", t, flags=re.UNICODE)]
    if not toks:
        return None
    return f" {op} ".join(toks)


def has_greek(text: str) -> bool:
    return bool(_GREEK_RE.search(text or ""))


def _like_to_glob(pat: str) -> str:
    return pat.replace("%", "*").replace("_", "?")


def _source_for_rowid(files: List[Tuple[int, int, str]], rowid: int) -> str:
    # files: sorted list of (base_rowid, n_docs, source)
    lo, hi = 0, len(files) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        base, n, src = files[mid]
        if rowid < base:
            hi = mid - 1
        elif rowid >= base + n:
            lo = mid + 1
        else:
            return src
    return ""


def _file_ranges(con: sqlite3.Connection, tbl: str) -> List[Tuple[int, int, str]]:
    rows = con.execute(
        "SELECT base_rowid, n_docs, source FROM files WHERE tbl=? ORDER BY base_rowid", (tbl,)
    ).fetchall()
    return [(int(b), int(n), s) for b, n, s in rows]


def _make_snippet(content: str, tokens: List[str], width: int = 170) -> str:
    """Small Python snippet builder (replaces FTS5 snippet(), which is costly
    through the external-content view)."""
    if not content:
        return ""
    low = content.lower()
    pos = -1
    for t in tokens:
        p = low.find(t)
        if p >= 0 and (pos < 0 or p < pos):
            pos = p
    if pos < 0:
        a, b = 0, min(len(content), width)
    else:
        a = max(0, pos - 55)
        b = min(len(content), pos + width - 55)
    snip = content[a:b]
    for t in tokens:
        if len(t) < 2:
            continue
        try:
            snip = re.sub(re.escape(t), lambda m: "[" + m.group(0) + "]", snip, flags=re.IGNORECASE)
        except re.error:
            pass
    snip = re.sub(r"\s+", " ", snip).strip()
    return ("…" if a > 0 else "") + snip + (" …" if b < len(content) else "")


def _search_table(con: sqlite3.Connection, tbl: str, tokens: List[str], k: int,
                  files: Optional[List[Tuple[int, int, str]]] = None) -> List[Dict[str, Any]]:
    """Search one FTS5 table; returns ranked hits with snippets.

    Two ranking paths:
    * normal: FTS5 bm25 (fast when few documents match the term);
    * fast path for very common tokens (df > 12000): bm25 evaluates docsize for
      every matching document (~0.1 ms each), so a common word would take tens
      of seconds.  Instead take up to 500 rowid-ordered matches and rank them in
      Python by occurrences in title/content + a short-document prior.
    """
    if files is None:
        files = _file_ranges(con, tbl)
    res: List[Dict[str, Any]] = []
    seen = set()

    def _df(t: str, cap: int = 60001) -> int:
        try:
            return int(con.execute(
                f"SELECT count(*) FROM (SELECT rowid FROM {tbl} WHERE {tbl} MATCH ? LIMIT {cap})", (t,)
            ).fetchone()[0])
        except sqlite3.Error:
            return 0

    def _emit(ids_with_scores: List[Tuple[int, float]]) -> None:
        todo = [rid for rid, _ in ids_with_scores if rid not in seen]
        if not todo:
            return
        marks = ",".join("?" for _ in todo)
        try:
            blobs = dict(con.execute(f"SELECT id, z FROM docstore WHERE id IN ({marks})", todo).fetchall())
        except sqlite3.Error:
            blobs = {}
        for rowid, score in ids_with_scores:
            rid = int(rowid)
            if rid in seen:
                continue
            title, content = "", ""
            zb = blobs.get(rid)
            if zb is not None:
                try:
                    title, content = _decode_blob(bytes(zb))
                except Exception:
                    title, content = "", ""
            seen.add(rid)
            res.append({
                "rowid": rid,
                "score": round(float(score), 4),
                "title": (title or "").strip(),
                "snippet": _make_snippet(content, tokens).strip(),
                "text": ((title or "").strip() + ". " + (content or ""))[:1200],
                "source": _source_for_rowid(files, rid),
                "table": tbl,
            })

    def _run_bm25(expr: str, limit: int) -> None:
        try:
            top = con.execute(
                f"SELECT rowid, bm25({tbl}, 3.0, 1.0) AS s FROM {tbl} "
                f"WHERE {tbl} MATCH ? ORDER BY s LIMIT ?",
                (expr, limit),
            ).fetchall()
        except sqlite3.Error:
            top = []
        _emit([(int(r[0]), -float(r[1])) for r in top])

    def _run_fast(expr: str, limit: int = 480) -> None:
        # sample matches across the whole rowid space in bands so the candidates
        # are not all from the first corpus files
        try:
            max_id = int(con.execute("SELECT COALESCE(MAX(id), 0) FROM docstore").fetchone()[0])
        except sqlite3.Error:
            max_id = 0
        ids: List[int] = []
        try:
            if max_id > 0:
                nb = 12
                per = max(12, limit // nb)
                for b in range(nb):
                    lo = 1 + b * max_id // nb
                    hi = (b + 1) * max_id // nb
                    rows = con.execute(
                        f"SELECT rowid FROM {tbl} WHERE {tbl} MATCH ? AND rowid BETWEEN ? AND ? LIMIT ?",
                        (expr, lo, hi, per),
                    ).fetchall()
                    ids.extend(int(r[0]) for r in rows)
            else:
                ids = [int(r[0]) for r in con.execute(
                    f"SELECT rowid FROM {tbl} WHERE {tbl} MATCH ? LIMIT ?", (expr, limit)
                ).fetchall()]
        except sqlite3.Error:
            ids = []
        if not ids:
            return
        marks = ",".join("?" for _ in ids)
        try:
            blobs = dict(con.execute(f"SELECT id, z FROM docstore WHERE id IN ({marks})", ids).fetchall())
        except sqlite3.Error:
            blobs = {}
        scored = []
        for rid in ids:
            if rid in seen or rid not in blobs:
                continue
            try:
                title, content = _decode_blob(bytes(blobs[rid]))
            except Exception:
                continue
            lt, lc = (title or "").lower(), (content or "").lower()
            sc = 0.0
            for t in tokens:
                sc += 6.0 * min(lt.count(t), 3) + min(lc.count(t), 8)
            sc += 2.0 * 150.0 / (len(content) + 150.0)
            scored.append((rid, sc))
        scored.sort(key=lambda x: -x[1])
        _emit(scored)

    dfs = {t: _df(t) for t in tokens}
    use_fast = bool(tokens) and max(dfs.values()) > 12000
    expr_and = build_match_expr(tokens, "AND")
    if expr_and:
        if use_fast:
            _run_fast(expr_and)
        else:
            _run_bm25(expr_and, k * 2)
    # OR fallback only for tokens whose posting list is not huge: an OR over
    # common words would scan millions of postings and take tens of seconds.
    if len(res) < k and len(tokens) > 1:
        sel = [t for t in tokens[:8] if 0 < dfs.get(t, 0) <= 50000]
        if sel:
            expr_or = build_match_expr(sel, "OR")
            if expr_or:
                if use_fast:
                    _run_fast(expr_or)
                else:
                    _run_bm25(expr_or, k * 2)
    res.sort(key=lambda r: -r["score"])
    return res[:k]


def _reranker():
    try:
        from .reranker import get_reranker
        return get_reranker()
    except Exception:
        return None


def search_db(db_path: Path | str, query: str, k: int = 8, rerank: Optional[bool] = None) -> List[Dict[str, Any]]:
    """Search one SQLite knowledge DB (docs + docs_el for Greek queries).

    Retrieves a wider FTS5 candidate pool (10) and, when the CPU cross-encoder
    reranker is available, re-orders it and returns the top ``k``.
    """
    tokens = tokenize_query(query)
    if not tokens:
        return []
    rr = _reranker() if rerank is not False else None
    cand_k = max(k, 10) if rr is not None else k
    con = open_db(db_path)
    try:
        out: List[Dict[str, Any]] = []
        tables = ["docs", "docs_el"] if has_greek(query) else ["docs"]
        for tbl in tables:
            out.extend(_search_table(con, tbl, tokens, cand_k))
        if not out and has_greek(query):
            out.extend(_search_table(con, "docs", tokens, cand_k))
        out.sort(key=lambda r: -r["score"])
        out = out[:cand_k]
    finally:
        con.close()
    if rr is not None and len(out) > 1:
        try:
            texts = [h.get("text") or (h.get("title", "") + ". " + h.get("snippet", "")) for h in out]
            scores = rr.score(query, texts)
            for h, sc in zip(out, scores):
                h["rerank_score"] = round(float(sc), 4)
            out.sort(key=lambda r: -r.get("rerank_score", -1e9))
        except Exception:
            pass
    return out[:k]


def search_group(group: str, query: str, k: int = 8) -> List[Dict[str, Any]]:
    """Search one knowledge group. Returns ranked hits (best first)."""
    db = DB_DIR / f"{group}.sqlite"
    if not db.exists():
        raise FileNotFoundError(f"knowledge DB missing for group '{group}': {db}")
    return search_db(db, query, k=k)


def format_hits(group: str, query: str, hits: List[Dict[str, Any]], max_chars: int = 1500) -> str:
    """Render hits as compact text for the agent OBSERVATION block."""
    if not hits:
        return f"No results in {group} for: {query}"
    lines = []
    used = 0
    for i, h in enumerate(hits, 1):
        title = h.get("title") or "(untitled)"
        snip = re.sub(r"\s+", " ", h.get("snippet", "")).strip()
        line = f"{i}. [{h.get('source', '')}] {title[:120]} — {snip[:380]}"
        if used + len(line) > max_chars and lines:
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def search_tool(group: str, query: str, k: int = 5) -> str:
    """Tool entry point used by the agent: returns formatted text (never raises)."""
    if not query or not query.strip():
        return f"ERROR: {group} search needs a non-empty query"
    try:
        hits = search_group(group, query, k=k)
    except FileNotFoundError:
        return f"ERROR: knowledge base '{group}' is not available"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {group} search failed: {exc}"
    return format_hits(group, query, hits)


def search_wiki(query: str, k: int = 5) -> str:
    return search_tool("wiki", query, k=k)


def search_code(query: str, k: int = 5) -> str:
    return search_tool("code", query, k=k)


def search_science(query: str, k: int = 5) -> str:
    return search_tool("science", query, k=k)


def search_books(query: str, k: int = 5) -> str:
    return search_tool("books", query, k=k)


def search_general_qa(query: str, k: int = 5) -> str:
    return search_tool("general_qa", query, k=k)


# ------------------------------------------------------------- raw extraction
def _clean(s: Any) -> str:
    return str(s).replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n") if s is not None else ""


def _first_line(text: str, n: int = 110) -> str:
    for ln in text.splitlines():
        ln = ln.strip().lstrip("#").strip()
        if len(ln) >= 3:
            return ln[:n]
    return text[:n]


def _row_to_text_pair(obj: Any) -> Tuple[str, str]:
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except Exception:
            return "", obj
    if isinstance(obj, dict):
        t = obj.get("title") or obj.get("name") or ""
        if obj.get("text") is not None and not isinstance(obj.get("text"), (dict, list)):
            c = obj.get("text")
        elif obj.get("content") is not None and not isinstance(obj.get("content"), (dict, list)):
            c = obj.get("content")
        elif obj.get("abstract") is not None:
            c = obj.get("abstract")
        else:
            c = " ".join(f"{k}: {v}" for k, v in obj.items() if isinstance(v, (str, int, float)))
        return _clean(t), _clean(c)
    return "", _clean(obj)


# source -> adapter name
ADAPTERS: Dict[str, str] = {
    "wikipedia_en": "wiki", "wikipedia_el": "wiki_el", "wikipedia_simple": "wiki", "wikivoyage_en": "wiki",
    "wikihow": "wikihow", "wikihow_goalstep": "csv_kv",
    "stackoverflow": "stackoverflow", "archwiki": "archwiki", "manpages": "manpages",
    "fineweb_edu": "fineweb", "cosmopedia_math": "cosmopedia", "cosmopedia_khan": "cosmopedia",
    "cosmopedia_openstax": "cosmopedia", "cosmopedia_stanford": "cosmopedia",
    "arxiv_abstracts": "arxiv", "pubmed_abstracts": "pubmed",
    "gutenberg": "gutenberg", "openstax_text": "txtfile", "openstax_paragraphs": "openstax_book",
    "sep": "jsonl_kv", "libretexts": "dolma", "libretexts_filtered": "dolma",
    "eli5": "eli5", "natural_questions": "nq",
}


def _adapt(adapter: str, row: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    if adapter == "wiki":
        t = _clean(row.get("title"))
        c = _clean(row.get("text"))
        return (t, c)
    if adapter == "wikihow":
        c = _clean(row.get("text"))
        m = re.search(r"Title:\s*([^\n]{3,200})", c)
        t = m.group(1).strip() if m else _first_line(c)
        return (t, c)
    if adapter == "stackoverflow":
        c = _clean(row.get("content"))
        t = _first_line(c)
        return (t, c)
    if adapter == "archwiki":
        if "lang" in row and row.get("lang") not in ("en", "", None):
            return None
        return (_clean(row.get("title")), _clean(row.get("content")))
    if adapter == "manpages":
        msgs = row.get("messages")
        if isinstance(msgs, list):
            parts = []
            q = ""
            for m in msgs:
                if isinstance(m, dict):
                    val = _clean(m.get("content"))
                    if m.get("role") == "user" and not q:
                        q = val
                    parts.append(val)
            c = "\n\n".join(p for p in parts if p)
            return (_first_line(q), c)
        return _row_to_text_pair(row)
    if adapter == "fineweb":
        return (_clean(row.get("url")), _clean(row.get("text")))
    if adapter == "cosmopedia":
        c = _clean(row.get("text"))
        return (_first_line(c), c)
    if adapter == "arxiv":
        md = row.get("metadata")
        t = ""
        if isinstance(md, dict):
            t = _clean(md.get("title") or "")
        c = _clean(row.get("text"))
        return (t or _first_line(c), c)
    if adapter == "pubmed":
        t = _clean(row.get("title"))
        c = _clean(row.get("abstract"))
        return (t, (t + "\n\n" + c) if t and c else (c or t))
    if adapter == "gutenberg":
        t = ""
        md = row.get("METADATA") or row.get("metadata")
        if isinstance(md, str):
            try:
                md = json.loads(md)
            except Exception:
                md = None
        if isinstance(md, dict):
            t = _clean(md.get("title") or "")
        c = _clean(row.get("TEXT") if row.get("TEXT") is not None else row.get("text"))
        return (t or _first_line(c), c)
    if adapter == "txtfile":
        c = _clean(ctx.get("raw_text", ""))
        return (_clean(ctx.get("stem", "")), c)
    if adapter == "jsonl_kv":
        # flexible: prefer explicit fields when present
        for tk in ("title", "question", "problem", "instruction", "header"):
            if row.get(tk):
                t = _clean(row.get(tk))
                for ck in ("text", "content", "completion", "answer", "solution", "body", "document", "passage", "context", "paragraph"):
                    if row.get(ck):
                        return (t, _clean(row.get(ck)))
                return (t, _clean(" ".join(str(v) for k, v in row.items() if isinstance(v, str) and k != tk)))
        return _row_to_text_pair(row)
    if adapter == "dolma":
        c = _clean(row.get("text"))
        t = ""
        md = row.get("metadata")
        if isinstance(md, dict):
            t = _clean(md.get("title") or "")
        return (t or _first_line(c), c)
    if adapter == "eli5":
        q = _clean(row.get("question"))
        a = _clean(row.get("answer"))
        return (q, a if a else q)
    if adapter == "nq":
        q = _clean(row.get("question")) or _clean(row.get("title"))
        parts = []
        sa = row.get("short_answers")
        if isinstance(sa, list) and sa:
            parts.append("Short answer: " + " | ".join(_clean(x) for x in sa[:3]))
        la = row.get("long_answers")
        if isinstance(la, list) and la:
            parts.append("Answer: " + _clean(la[0])[:4000])
        if not parts:
            parts.append(_clean(row.get("document"))[:4000])
        return (q, q + "\n\n" + "\n".join(parts))
    if adapter == "openstax_book":
        buf = []

        def walk(o):
            if isinstance(o, dict):
                t = o.get("title")
                if isinstance(t, str) and t.strip() and len(t) < 200:
                    buf.append("\n## " + t.strip())
                for k, v in o.items():
                    if k == "title":
                        continue
                    if isinstance(v, str) and len(v) > 40:
                        buf.append(v)
                    elif isinstance(v, (dict, list)):
                        walk(v)
            elif isinstance(o, list):
                for x in o:
                    walk(x)

        walk(row.get("chapters"))
        return (_clean(row.get("book_title")), _clean("\n".join(buf)))
    if adapter == "csv_kv":
        t = _first_line(_clean(row.get("startphrase") or row.get("sent1") or next(iter(row.values()), "")))
        return (t, _clean(" | ".join(str(v) for v in row.values() if v is not None and str(v) != "")))
    # generic fallback
    return _row_to_text_pair(row)


def _iter_parquet(path: Path, batch: int = 512) -> Iterable[Dict[str, Any]]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(path))
    for b in pf.iter_batches(batch_size=batch):
        d = b.to_pydict()
        keys = list(d.keys())
        n = len(d[keys[0]]) if keys else 0
        for i in range(n):
            yield {k: d[k][i] for k in keys}


def _iter_jsonl(path: Path, gzip_file: bool = False) -> Iterable[Any]:
    import gzip as _gz
    op = _gz.open if gzip_file or str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def iter_file_docs(source: str, path: Path) -> Iterable[Tuple[str, str, str]]:
    """Yield (title, content, table) for every document in one raw file.

    table is 'docs' for English, 'docs_el' for Greek.
    """
    adapter = ADAPTERS.get(source, "generic")
    p = str(path)
    ctx: Dict[str, Any] = {"stem": Path(p).stem}
    ctx["greek"] = adapter == "wiki_el" or source.endswith("_el") or "wikipedia_el" in p.replace("\\", "/")

    def emit(row):
        try:
            pair = _adapt(adapter, row, ctx)
        except Exception:
            return None
        if not pair:
            return None
        t, c = pair
        if not c or not c.strip():
            return None
        tbl = "docs_el" if ctx.get("greek") else "docs"
        if tbl == "docs_el":
            t = strip_diacritics(t)
            c = strip_diacritics(c)
        return (t, c, tbl)

    low = p.lower()
    if low.endswith(".parquet"):
        from loopmoe.knowledge import _iter_parquet as _ip
        _batch = 32 if source == "gutenberg" else 512
        for row in _ip(path, batch=_batch):
            out = emit(row)
            if out:
                yield out
    elif low.endswith(".jsonl"):
        for row in _iter_jsonl(path):
            out = emit(row)
            if out:
                yield out
    elif low.endswith(".jsonl.gz") or low.endswith(".json.gz"):
        for row in _iter_jsonl(path, gzip_file=True):
            out = emit(row)
            if out:
                yield out
    elif low.endswith(".csv"):
        import csv
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as fh:
            rd = csv.DictReader(fh)
            for row in rd:
                out = emit(row)
                if out:
                    yield out
    elif low.endswith((".txt", ".md")):
        try:
            ctx["raw_text"] = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return
        out = emit({})
        if out:
            yield out
    elif low.endswith(".json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return
        items = data if isinstance(data, list) else (data.get("data", []) if isinstance(data, dict) else [])
        for row in items:
            out = emit(row)
            if out:
                yield out
    else:
        # unknown: try jsonl
        try:
            for row in _iter_jsonl(path):
                out = emit(row)
                if out:
                    yield out
        except Exception:
            return
