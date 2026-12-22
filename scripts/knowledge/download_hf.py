"""Download a directory (or file subset) of a HuggingFace dataset repository.

Uses the HF tree API to enumerate files (with gentle 429 backoff) and curls
each file with resume support into a mirrored local directory.  Every finished
file is appended to a JSONL manifest with expected/actual byte sizes.

Example::

    python scripts/knowledge/download_hf.py --repo wikimedia/wikipedia \
        --subdir 20231101.en --out F:\\knowledge\\raw\\wiki\\wikipedia
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

HF = "https://huggingface.co"


def api(path: str, tries: int = 6) -> Any:
    for t in range(tries):
        try:
            req = urllib.request.Request(HF + path, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429 and t < tries - 1:
                time.sleep(8 + 8 * t)
                continue
            raise
        except Exception:
            if t < tries - 1:
                time.sleep(3 + 2 * t)
                continue
            raise
    raise RuntimeError("api retries exhausted")


def list_files(repo: str, subdir: str = "", recursive: bool = True) -> List[Dict[str, Any]]:
    """Return [{path, size}] for files under subdir (recursively)."""
    out: List[Dict[str, Any]] = []
    stack = [subdir.strip("/")]
    while stack:
        cur = stack.pop()
        path = f"/api/datasets/{repo}/tree/main" + (("/" + cur) if cur else "")
        entries = api(path)
        for e in entries:
            typ = e.get("type")
            p = e.get("path", "")
            if typ == "directory":
                if recursive:
                    stack.append(p)
            else:
                out.append({"path": p, "size": int(e.get("size") or 0)})
        time.sleep(0.6)
    out.sort(key=lambda x: x["path"])
    return out


def curl_download(url: str, dest: Path, expected: int, log=print) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected:
        return True
    part = dest.with_name(dest.name + ".part")
    cmd = [
        "curl.exe", "-L", "-C", "-", "--retry", "6", "--retry-delay", "3",
        "--retry-all-errors", "-sS", "--fail", "-o", str(part),
        "-H", "User-Agent: knowledge-dl/1.0", url,
    ]
    t0 = time.time()
    r = subprocess.run(cmd)
    if r.returncode != 0:
        log(f"[dl] FAIL rc={r.returncode} {url}")
        return False
    got = part.stat().st_size if part.exists() else -1
    if expected and got != expected:
        log(f"[dl] WARN size mismatch {dest.name}: got {got} expected {expected}")
    if dest.exists():
        dest.unlink()
    part.replace(dest)
    mb = got / 1e6
    dt = max(1e-3, time.time() - t0)
    log(f"[dl] ok {dest.name} {mb:.1f}MB in {dt:.1f}s ({mb / dt:.1f} MB/s)")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--subdir", default="")
    ap.add_argument("--out", required=True, help="local directory that mirrors the repo path (without repo root)")
    ap.add_argument("--include", default="", help="regex filter on repo path")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--max-gb", type=float, default=0.0)
    ap.add_argument("--manifest", default="F:/knowledge/manifest_downloads.jsonl")
    ap.add_argument("--no-recursive", action="store_true")
    args = ap.parse_args(argv)

    pat = re.compile(args.include) if args.include else None
    files = list_files(args.repo, args.subdir, recursive=not args.no_recursive)
    if pat:
        files = [f for f in files if pat.search(f["path"])]
    total = 0
    picked: List[Dict[str, Any]] = []
    for f in files:
        if args.max_files and len(picked) >= args.max_files:
            break
        if args.max_gb and (total + f["size"]) > args.max_gb * 1e9:
            continue
        picked.append(f)
        total += f["size"]
    print(f"[dl] {args.repo}/{args.subdir}: {len(picked)}/{len(files)} files, {total / 1e9:.2f} GB", flush=True)

    out_root = Path(args.out)
    man = Path(args.manifest)
    man.parent.mkdir(parents=True, exist_ok=True)
    ok = 0
    for f in picked:
        rel = f["path"]
        if rel.startswith(args.subdir.strip("/") + "/"):
            rel = rel[len(args.subdir.strip("/")) + 1:]
        dest = out_root / rel
        if dest.exists() and dest.stat().st_size == f["size"]:
            print(f"[dl] have {rel} ({f['size'] / 1e6:.1f}MB)", flush=True)
            ok += 1
            continue
        url = f"{HF}/datasets/{args.repo}/resolve/main/{f['path']}"
        good = curl_download(url, dest, f["size"])
        if not good:
            return 1
        rec = {"repo": args.repo, "path": f["path"], "local": str(dest), "bytes": dest.stat().st_size,
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with man.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        ok += 1
    print(f"[dl] done {ok}/{len(picked)} files -> {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
