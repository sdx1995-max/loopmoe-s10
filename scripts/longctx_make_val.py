"""Build a held-out long-context validation set (>= 9k tokens per doc).

Reads Project Gutenberg parquet files (raw books) and extracts a contiguous
~9000-token middle segment from 24 distinct books (different titles).  Saves
``data/longctx/val.jsonl`` with ``{"ids": [...], "title": ..., "source": "gutenberg"}``.

Usage: python scripts/longctx_make_val.py [--n 24] [--tokens 9000]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pyarrow.parquet as pq  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

OUT = ROOT / "data" / "longctx" / "val.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--tokens", type=int, default=9000)
    ap.add_argument("--file-start", type=int, default=34)
    ap.add_argument("--file-count", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    all_files = sorted(glob.glob("F:/knowledge/raw/books/gutenberg/*.parquet"))
    files = all_files[args.file_start: args.file_start + args.file_count]
    docs = []
    seen_titles = set()
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=16, columns=["TEXT", "METADATA"]):
            d = b.to_pydict()
            for text, meta in zip(d["TEXT"], d["METADATA"]):
                if not text or len(text) < 60000:
                    continue
                title = ""
                try:
                    title = str(json.loads(meta).get("title", ""))[:120]
                except Exception:
                    pass
                if title in seen_titles:
                    continue
                ids = tok.encode(text)
                if len(ids) < args.tokens + 500:
                    continue
                # middle segment (avoid front matter)
                start = (len(ids) - args.tokens) // 2
                seg = ids[start:start + args.tokens]
                seen_titles.add(title)
                docs.append({"ids": seg, "title": title, "source": "gutenberg"})
                print(f"doc {len(docs)}: {title[:60]} ({len(ids)} tokens)", flush=True)
                if len(docs) >= args.n:
                    break
            if len(docs) >= args.n:
                break
        if len(docs) >= args.n:
            break
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d) + "\n")
    print(f"wrote {len(docs)} docs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
