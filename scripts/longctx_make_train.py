"""Create a packed token stream for long-context fine-tuning (uint16 .bin).

Sources (from F:/knowledge/raw): Gutenberg books, Wikipedia EN, FineWeb-Edu and
StackOverflow, mixed by token quota.  Documents are concatenated with EOS so a
random 8192-token crop looks like natural multi-document packing.

Usage: python scripts/longctx_make_train.py [--tokens 24000000]
"""
from __future__ import annotations

import argparse
import glob
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

OUT = ROOT / "data" / "longctx" / "train.bin"


def iter_texts(source: str, rng: random.Random):
    if source == "gutenberg":
        files = sorted(glob.glob("F:/knowledge/raw/books/gutenberg/*.parquet"))[:34]
        rng.shuffle(files)
        for f in files:
            pf = pq.ParquetFile(f)
            for b in pf.iter_batches(batch_size=8, columns=["TEXT"]):
                for t in b.to_pydict()["TEXT"]:
                    if t and len(t) > 1000:
                        yield t
    elif source == "instruct":
        import json as _json
        p = ROOT / "data" / "sft" / "train.jsonl"
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        idx = list(range(len(lines)))
        rng.shuffle(idx)
        for i in idx:
            try:
                ex = _json.loads(lines[i])
            except Exception:
                continue
            if ex.get("prompt_kind", "plain") != "plain":
                continue
            instr = str(ex.get("instruction", "")).strip()
            resp = str(ex.get("response", "")).strip()
            if instr and resp:
                yield f"### Instruction:\n{instr}\n\n### Response:\n{resp}"
    elif source == "wiki":
        files = sorted(glob.glob("F:/knowledge/raw/wiki/wikipedia_en/*.parquet"))
        rng.shuffle(files)
        for f in files:
            pf = pq.ParquetFile(f)
            for b in pf.iter_batches(batch_size=512, columns=["title", "text"]):
                d = b.to_pydict()
                for t, x in zip(d["title"], d["text"]):
                    if x and len(x) > 800:
                        yield (t or "") + "\n" + x
    elif source == "fineweb":
        files = sorted(glob.glob("F:/knowledge/raw/science/fineweb_edu/*.parquet"))
        rng.shuffle(files)
        for f in files:
            pf = pq.ParquetFile(f)
            for b in pf.iter_batches(batch_size=256, columns=["text"]):
                for t in b.to_pydict()["text"]:
                    if t and len(t) > 800:
                        yield t
    elif source == "code":
        files = sorted(glob.glob("F:/knowledge/raw/code/stackoverflow/*.parquet"))
        rng.shuffle(files)
        for f in files:
            pf = pq.ParquetFile(f)
            for b in pf.iter_batches(batch_size=256, columns=["content"]):
                for t in b.to_pydict()["content"]:
                    if t and len(t) > 300:
                        yield t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=24_000_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    eos = int(getattr(tok, "eos_id", 8191))
    quotas = {"gutenberg": 0.40, "wiki": 0.22, "fineweb": 0.18, "code": 0.10, "instruct": 0.10}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    arr = np.empty(args.tokens, dtype=np.uint16)
    pos = 0
    for source, frac in quotas.items():
        target = int(args.tokens * frac)
        got = 0
        n_docs = 0
        for text in iter_texts(source, rng):
            ids = tok.encode(text)
            if not ids:
                continue
            take = min(len(ids), target - got, args.tokens - pos)
            arr[pos:pos + take] = np.asarray(ids[:take], dtype=np.uint16)
            pos += take
            got += take
            n_docs += 1
            if pos < args.tokens:
                arr[pos] = eos
                pos += 1
                got += 1
            if got >= target or pos >= args.tokens:
                break
        total += got
        print(f"{source}: {got:,} tokens from {n_docs} docs (pos={pos:,})", flush=True)
    arr = arr[:pos]
    arr.tofile(str(out_path))
    print(f"wrote {pos:,} tokens ({pos * 2 / 1e6:.1f} MB) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
