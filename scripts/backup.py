"""Safe backup of the best model artifacts to a separate disk with SHA-256 verify.

Usage:
    python scripts/backup.py --dest D:/loopmoe_backup_2026-12-21 \
        checkpoints/s10_grpo1/step_0010.pt checkpoints/s10_st3_e17/latest.pt \
        data/tokenizer.json data/lookup.json src/loopmoe scripts tests reports_s10

Directories are copied recursively (py/json/jsonl/log/txt/md files only for
source dirs; all files under checkpoints are copied whole-file).  A manifest
with size + sha256 is written and then re-verified from disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_NAMES = {"__pycache__", ".pytest_cache"}
SRC_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".yaml", ".yml", ".txt", ".log"}


def sha256(path: Path, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect(items):
    files = []
    for it in items:
        p = Path(it)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if not f.is_file():
                    continue
                if any(part in SKIP_NAMES for part in f.parts):
                    continue
                if p.name in ("src", "scripts", "tests", "reports_s10") and f.suffix not in SRC_SUFFIXES:
                    continue
                files.append((f, f.relative_to(ROOT) if str(f).startswith(str(ROOT)) else Path(p.name) / f.relative_to(p)))
        elif p.is_file():
            files.append((p, p.relative_to(ROOT) if str(p).startswith(str(ROOT)) else Path(p.name)))
        else:
            print(f"WARN missing: {it}")
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--update", action="store_true", help="re-copy into existing backup (keep manifest entries)")
    ap.add_argument("items", nargs="+")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    man_path = dest / "manifest.json"
    manifest = json.loads(man_path.read_text()) if (args.update and man_path.exists()) else {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}
    files = collect(args.items)
    total = 0
    copied = 0
    for src, rel in files:
        rel = Path(*rel.parts)
        if rel.parts and rel.parts[0] == "..":
            rel = Path(src.name)
        # flatten checkpoint dir prefix a little: keep repo-relative path
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        same = out.exists() and out.stat().st_size == src.stat().st_size and sha256(out) == sha256(src)
        if not same:
            if out.exists():
                out.unlink()
            shutil.copy2(src, out)
            copied += 1
        manifest["files"][str(rel).replace("\\", "/")] = {
            "size": out.stat().st_size, "sha256": sha256(out), "src": str(src.relative_to(ROOT) if str(src).startswith(str(ROOT)) else src),
        }
        total += out.stat().st_size
    manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["total_bytes"] = total
    man_path.write_text(json.dumps(manifest, indent=1))
    # verify read-back
    bad = 0
    for rel, meta in manifest["files"].items():
        p = dest / rel
        if not p.exists() or sha256(p) != meta["sha256"] or p.stat().st_size != meta["size"]:
            bad += 1
            print("VERIFY FAIL", rel)
    print(f"backup -> {dest}: {len(files)} files, {total / 1e9:.2f} GB, copied {copied}, verify_failures={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
