"""Build a knowledge-group SQLite DB (zstd docstore + external-content FTS5).

Reads complete files under F:/knowledge/raw/<group>/<source>/ and writes
F:/knowledge/db/<group>.sqlite.  Idempotent: files already recorded in the
``files`` table are skipped, so it can be re-run as more files finish download.
Each raw file is inserted in a single transaction (a crash rolls the whole file
back; no partial orphans).

Usage:
    python scripts/knowledge/build_db.py --group wiki [--only-source NAME]
        [--limit-docs N] [--fresh] [--db PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe import knowledge as K  # noqa: E402

FLUSH = 1000


def expected_sizes() -> dict:
    if not K.PLAN_PATH.exists():
        return {}
    try:
        plan = json.loads(K.PLAN_PATH.read_text())
        return {str(Path(it["dest"]).resolve()).lower(): int(it["size"]) for it in plan.get("items", [])}
    except Exception:
        return {}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def list_files(group: str, only_source: str = "") -> list:
    root = K.RAW_DIR / group
    if not root.exists():
        return []
    out = []
    for src_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if only_source and src_dir.name != only_source:
            continue
        for f in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            if f.name.endswith(".part") or f.name.endswith(".part.part"):
                continue
            if f.suffix.lower() not in (".parquet", ".jsonl", ".json", ".gz", ".csv", ".txt", ".md"):
                continue
            out.append(f)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(K.GROUPS))
    ap.add_argument("--only-source", default="")
    ap.add_argument("--limit-docs", type=int, default=0, help="max docs per file (testing)")
    ap.add_argument("--fresh", action="store_true", help="delete existing DB first")
    ap.add_argument("--db", default="")
    args = ap.parse_args(argv)
    group = args.group
    db_path = Path(args.db) if args.db else (K.DB_DIR / f"{group}.sqlite")
    if args.fresh and db_path.exists():
        for suf in ("", "-wal", "-shm"):
            p = Path(str(db_path) + suf)
            if p.exists():
                p.unlink()
    con = K.open_db(db_path, create=True)
    done = set(r[0] for r in con.execute("SELECT path FROM files").fetchall())
    exp = expected_sizes()
    files = list_files(group, args.only_source)
    log(f"[{group}] db={db_path} files_found={len(files)} already={len(done)}")
    t_all = time.time()
    total_docs = 0
    total_chars = 0
    for f in files:
        rel = str(f.relative_to(K.RAW_DIR / group)).replace("\\", "/")
        src = f.relative_to(K.RAW_DIR / group).parts[0]
        if rel in done:
            continue
        size = f.stat().st_size
        want = exp.get(str(f.resolve()).lower())
        if want is not None and size != want:
            log(f"[{group}] skip not-ready {rel}: {size}/{want} bytes")
            continue
        if want is None and f.name.endswith(".part"):
            continue
        t0 = time.time()
        tbl_main = "docs_el" if (src.endswith("_el") or "wikipedia_el" in str(f).replace("\\", "/")) else "docs"
        prog = con.execute("SELECT base_rowid, docs_done FROM progress WHERE path=?", (rel,)).fetchone()
        if prog:
            base, skip = int(prog[0]), int(prog[1])
            if skip > 0:
                log(f"[{group}] resume {rel} from doc {skip}")
        else:
            base, skip = int(con.execute("SELECT COALESCE(MAX(id), 0) FROM docstore").fetchone()[0]) + 1, 0
        next_id = base + skip
        done_in_file = skip
        chars = 0
        batch_store = []
        batch_fts = {"docs": [], "docs_el": []}

        def flush(commit_progress: bool) -> None:
            nonlocal done_in_file
            if not batch_store:
                return
            con.execute("BEGIN")
            con.executemany("INSERT INTO docstore(id, z) VALUES (?,?)", batch_store)
            batch_store.clear()
            for tname, rows in batch_fts.items():
                if rows:
                    con.executemany(f"INSERT INTO {tname}(rowid, title, content) VALUES (?,?,?)", rows)
                    rows.clear()
            if commit_progress:
                con.execute(
                    "INSERT INTO progress(path, source, base_rowid, docs_done, tbl) VALUES (?,?,?,?,?) "
                    "ON CONFLICT(path) DO UPDATE SET docs_done=excluded.docs_done, tbl=excluded.tbl",
                    (rel, src, base, done_in_file, tbl_main),
                )
            con.execute("COMMIT")

        ok_file = False
        try:
            n_seen = 0
            for title, content, tbl in K.iter_file_docs(src, f):
                n_seen += 1
                if args.limit_docs and n_seen > args.limit_docs:
                    break
                if n_seen <= skip:
                    continue
                z = K.compress_doc(title, content)
                rid = next_id
                next_id += 1
                batch_store.append((rid, z))
                batch_fts[tbl].append((rid, title, content))
                done_in_file += 1
                chars += len(content)
                if len(batch_store) >= FLUSH:
                    flush(commit_progress=True)
            # final chunk + files row + progress cleanup in one transaction
            con.execute("BEGIN")
            if batch_store:
                con.executemany("INSERT INTO docstore(id, z) VALUES (?,?)", batch_store)
                batch_store.clear()
                for tname, rows in batch_fts.items():
                    if rows:
                        con.executemany(f"INSERT INTO {tname}(rowid, title, content) VALUES (?,?,?)", rows)
                        rows.clear()
            con.execute(
                "INSERT INTO files(source, path, base_rowid, n_docs, tbl) VALUES (?,?,?,?,?)",
                (src, rel, base, done_in_file, tbl_main),
            )
            con.execute("DELETE FROM progress WHERE path=?", (rel,))
            con.execute("COMMIT")
            ok_file = True
        except Exception as exc:  # noqa: BLE001
            try:
                con.execute("ROLLBACK")
            except Exception:
                pass
            log(f"[{group}] FAIL {rel}: {type(exc).__name__}: {exc}")
            continue
        if not ok_file:
            continue
        dt = max(1e-3, time.time() - t0)
        total_docs += done_in_file
        total_chars += chars
        db_mb = db_path.stat().st_size / 1e6 if db_path.exists() else 0
        try:
            con.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except Exception:
            pass
        log(f"[{group}] {rel}: {done_in_file} docs {chars / 1e6:.1f}MB text in {dt:.1f}s ({chars / 1e6 / dt:.1f} MB/s) | db {db_mb:.0f}MB")
    dt_all = time.time() - t_all
    db_mb = db_path.stat().st_size / 1e6 if db_path.exists() else 0
    ndocs_db = con.execute("SELECT COALESCE(SUM(n_docs),0) FROM files").fetchone()[0]
    log(f"[{group}] DONE +{total_docs} docs ({total_chars / 1e6:.1f}MB text) in {dt_all:.0f}s | total in db={ndocs_db} docs, db={db_mb:.0f}MB")
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except Exception:
        pass
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
