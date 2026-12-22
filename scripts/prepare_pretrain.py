"""Tokenize the 500M-token pretraining mixture into uint16 shards + manifest.

Usage examples::

    python scripts/prepare_pretrain.py --workers 20
    python scripts/prepare_pretrain.py --scale 0.002 --out data/shards/pretrain_smoke
    python scripts/prepare_pretrain.py --streams synth_math_easy,stack_c

Streams already present in the output manifest can be skipped with
``--skip-existing``.  ``--scale`` multiplies every stream's token target (for
smoke tests); the mixture shares in the manifest are unchanged.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.data import ShardWriter, build_manifest  # noqa: E402
from loopmoe.plan import PRETRAIN_DOMAINS, PRETRAIN_PLANS, iter_plan_streams  # noqa: E402
from loopmoe.sources import iter_source  # noqa: E402
from loopmoe.synthetic import registry  # noqa: E402
from loopmoe.tokenizer import DEFAULT_SPECIAL_TOKENS, BPETokenizer  # noqa: E402

_TOK: Optional[BPETokenizer] = None


def _init_worker(tokenizer_path: str) -> None:
    global _TOK
    _TOK = BPETokenizer.load(tokenizer_path)


def _encode_batch(texts: List[str]) -> np.ndarray:
    tok = _TOK
    assert tok is not None, "worker tokenizer was not initialised"
    eos = tok.eos_id
    parts: List[np.ndarray] = []
    for text in texts:
        ids = tok.encode(text)
        if eos is not None:
            ids.append(eos)
        parts.append(np.asarray(ids, dtype=np.uint16))
    if not parts:
        return np.empty(0, dtype=np.uint16)
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def _real_batches(source_name: str, max_chars: int = 200_000, max_docs: int = 4000) -> Iterator[List[str]]:
    batch: List[str] = []
    chars = 0
    for text in iter_source(source_name):
        if not text:
            continue
        batch.append(text)
        chars += len(text)
        if chars >= max_chars or len(batch) >= max_docs:
            yield batch
            batch = []
            chars = 0
    if batch:
        yield batch


def _synth_batches(gen_domain: str, bucket: str, seed: int, max_chars: int = 200_000, max_docs: int = 3000) -> Iterator[List[str]]:
    batch: List[str] = []
    chars = 0
    for ex in registry.iter_examples({gen_domain: 1.0}, count=10**9, seed=seed, difficulties=[bucket]):
        text = registry.format_sft(ex)
        batch.append(text)
        chars += len(text)
        if chars >= max_chars or len(batch) >= max_docs:
            yield batch
            batch = []
            chars = 0
    if batch:
        yield batch


def tokenize_stream(
    name: str,
    spec: dict,
    target_tokens: int,
    executor: ProcessPoolExecutor,
    workers: int,
    out_dir: Path,
    tok_path: Path,
    synth_seed_offset: int = 0,
) -> dict:
    for old in out_dir.glob(f"{name}-*.bin"):
        old.unlink()
    writer = ShardWriter(out_dir, prefix=name, shard_tokens=10_000_000)
    if spec["kind"] == "synth":
        seed = ((sum(ord(c) for c in name) * 1009 + 17) % 1_000_000) + int(synth_seed_offset)
        batches = _synth_batches(spec["gen_domain"], spec["bucket"], seed=seed)
    else:
        batches = _real_batches(spec["source"])

    from collections import deque

    pending = deque()
    it = iter(batches)
    exhausted = False
    total = 0
    t0 = time.time()
    last_log = t0
    max_inflight = max(2, workers * 2)
    while total < target_tokens:
        while not exhausted and len(pending) < max_inflight:
            try:
                batch = next(it)
            except StopIteration:
                exhausted = True
                break
            if batch:
                pending.append(executor.submit(_encode_batch, batch))
        if not pending:
            break
        fut = pending.popleft()
        arr = fut.result()
        take = min(int(arr.size), target_tokens - total)
        if take > 0:
            writer.write(arr[:take])
            total += take
        now = time.time()
        if now - last_log >= 15.0:
            rate = total / max(1e-9, now - t0)
            print(f"[prep]   {name:24s} {total/1e6:6.1f}/{target_tokens/1e6:.1f}M tok  {rate/1e3:5.1f}k tok/s", flush=True)
            last_log = now
    for f in pending:
        f.cancel()
    files, n_tokens = writer.close()
    dt = time.time() - t0
    rec = {
        "domain": spec["domain"],
        "kind": spec["kind"],
        "files": files,
        "n_tokens": n_tokens,
    }
    if spec["kind"] == "synth":
        rec["bucket"] = spec["bucket"]
    else:
        rec["share"] = float(spec["share"])
    print(
        f"[prep] {name:24s} {n_tokens/1e6:6.2f}M tok in {dt:5.1f}s "
        f"({n_tokens/max(dt,1e-9)/1e3:5.1f}k tok/s) -> {len(files)} file(s)",
        flush=True,
    )
    return rec


def _records_from_manifest(path: Path) -> Dict[str, dict]:
    import json

    if not path.exists():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records: Dict[str, dict] = {}
    for domain, dinfo in manifest.get("domains", {}).items():
        for name, sinfo in dinfo.get("streams", {}).items():
            files = list(sinfo.get("files", []))
            if not files or not all((path.parent / f).exists() for f in files):
                continue
            rec = {
                "domain": domain,
                "kind": sinfo.get("kind", "real"),
                "files": files,
                "n_tokens": int(sinfo.get("n_tokens", 0)),
            }
            if rec["kind"] == "synth":
                rec["bucket"] = sinfo["bucket"]
            else:
                rec["share"] = float(sinfo.get("share", 0.0))
            records[name] = rec
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "shards" / "pretrain"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 4))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every stream token target")
    ap.add_argument("--streams", default="", help="comma separated subset of stream names")
    ap.add_argument("--plan", choices=sorted(PRETRAIN_PLANS), default="v1", help="data mixture plan")
    ap.add_argument("--synth-seed-offset", type=int, default=0,
                    help="shift synthetic stream seeds (fresh synthetic examples for new plans)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path(args.tokenizer)
    tok = BPETokenizer.load(tok_path)
    assert tok.vocab_size == 8192 - len(DEFAULT_SPECIAL_TOKENS), (
        f"tokenizer regular vocab {tok.vocab_size} + specials != 8192"
    )

    manifest_path = out_dir / "manifest.json"
    records = _records_from_manifest(manifest_path)
    only = {s.strip() for s in args.streams.split(",") if s.strip()}

    plan_dict = PRETRAIN_PLANS[args.plan]
    plan_streams = list(iter_plan_streams(plan_dict))
    known = {n for n, _ in plan_streams}
    if only - known:
        raise SystemExit(f"unknown stream(s): {sorted(only - known)}")

    todo = []
    for name, spec in plan_streams:
        if only and name not in only:
            continue
        if args.skip_existing and name in records:
            continue
        todo.append((name, spec))
    # Largest targets first for better load balance across the pool at start.
    todo.sort(key=lambda kv: -kv[1]["tokens"])

    t_all = time.time()
    if todo:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(str(tok_path),)
        ) as executor:
            for name, spec in todo:
                target = max(1, int(round(spec["tokens"] * args.scale)))
                rec = tokenize_stream(
                    name, spec, target, executor, args.workers, out_dir, tok_path,
                    synth_seed_offset=args.synth_seed_offset,
                )
                records[name] = rec

    # Drop records for streams that are no longer in the plan (should not happen).
    records = {k: v for k, v in records.items() if k in known}
    domain_meta = {
        d: {"synth_share": float(plan_dict[d]["synth_share"])} for d in PRETRAIN_DOMAINS
    }
    manifest = build_manifest(
        out_dir,
        records,
        domain_meta,
        eos_id=tok.eos_id if tok.eos_id is not None else 8191,
        pad_id=tok.pad_id if tok.pad_id is not None else 8189,
        bos_id=tok.bos_id if tok.bos_id is not None else 8190,
        vocab_size=tok.total_vocab_size,
    )
    missing = sorted(known - set(records))
    manifest["complete"] = not missing
    manifest["missing_streams"] = missing
    manifest["scale"] = args.scale
    manifest["plan"] = args.plan
    manifest["synth_seed_offset"] = args.synth_seed_offset
    manifest_path.write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8")

    total_tokens = sum(r["n_tokens"] for r in records.values())
    print(
        f"[prep] manifest {manifest_path}: {len(records)}/{len(known)} streams, "
        f"{total_tokens/1e6:.2f}M tokens, {time.time() - t_all:.1f}s",
        flush=True,
    )
    if missing:
        print(f"[prep] MISSING streams: {missing}", flush=True)


if __name__ == "__main__":
    main()
