"""Download all files in F:\\knowledge\\plan.json with resume, stall detection,
HTTP fail-fast and hf-mirror fallback.

- curl -C - resumes partial downloads; --speed-limit/--speed-time aborts
  stalled connections within ~40 s instead of hanging forever.
- 401/403/404/410 are permanent failures (gated/missing): reported once, no retry.
- transient errors (DNS/reset/timeout) retry on alternated primary / hf-mirror.
- verified byte size against the HuggingFace tree listing; writes one JSONL
  line per finished file into F:\\knowledge\\manifest.jsonl.

Run with ``python -u`` for live progress.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path("F:/knowledge")
MANIFEST = ROOT / "manifest.jsonl"
LOG = ROOT / "logs" / "download.log"
MIRROR = "https://hf-mirror.com"

lock = threading.Lock()
done_bytes = 0
total_bytes = 0
done_files = 0
total_files = 0
failed: list = []
perm_failed: list = []
t0 = time.time()
_last_log = [0.0]


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with lock:
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def manifest_add(rec: dict) -> None:
    with lock:
        with MANIFEST.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


def mirror_url(url: str) -> str:
    return url.replace("https://huggingface.co/", MIRROR + "/", 1)


def fetch(item: dict) -> str:
    """Return 'ok', 'skip', 'perm' or 'fail'."""
    dest = Path(item["dest"])
    expected = int(item["size"])
    if dest.exists() and dest.stat().st_size == expected:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.exists() and part.stat().st_size == expected:
        dest.unlink(missing_ok=True)
        os.replace(part, dest)
        return "skip"
    max_attempts = 12
    for attempt in range(max_attempts):
        # primary on even attempts, mirror fallback on odd attempts after failures
        url = item["url"] if attempt % 2 == 0 else mirror_url(item["url"])
        cmd = [
            "curl.exe", "-4", "-L", "-C", "-", "--connect-timeout", "20",
            "--speed-limit", "20000", "--speed-time", "40", "--max-time", "3600",
            "-sS", "--fail", "-w", "%{http_code}", "-o", str(part),
            "-H", "User-Agent: knowledge-dl/1.0", url,
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        last_size = part.stat().st_size if part.exists() else 0
        last_growth = time.time()
        aborted = False
        while proc.poll() is None:
            time.sleep(2.5)
            cur = part.stat().st_size if part.exists() else 0
            if cur != last_size:
                last_size = cur
                last_growth = time.time()
            elif time.time() - last_growth > 45:
                proc.kill()
                aborted = True
                break
        out, err_txt = proc.communicate()
        rc = -9 if aborted else proc.returncode
        code = (out or "").strip()[-3:]
        if aborted:
            log(f"[stall] {dest.name}: no growth for 45s, killed curl (have {last_size / 1e6:.1f}MB), retrying")
        if rc == 0:
            got = part.stat().st_size if part.exists() else -1
            if expected and got != expected:
                log(f"[size-mismatch] {dest.name}: got {got} expected {expected} (attempt {attempt + 1}, resuming)")
                time.sleep(2)
                continue
            dest.unlink(missing_ok=True)
            os.replace(part, dest)
            manifest_add({
                "group": item["group"], "source": item["source"], "repo": item["repo"],
                "path": item["path"], "local": str(dest), "bytes": got,
                "url": item["url"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            return "ok"
        err = (err_txt or "").strip().replace("\r", "").replace("\n", " ")[:140]
        if code in ("401", "403", "404", "410"):
            log(f"[GONE {code}] {item['source']}/{dest.name}: permanent failure, skipping")
            part.unlink(missing_ok=True)
            return "perm"
        if rc == 33:  # server cannot resume: restart from zero
            part.unlink(missing_ok=True)
            continue
        wait = min(12.0, 1.5 + 1.5 * attempt)
        if attempt < 6 or attempt % 3 == 0:
            log(f"[retry {attempt + 1}] {dest.name}: rc={rc} code={code} {err}")
        time.sleep(wait)
    return "fail"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--group", default="")
    args = ap.parse_args()
    plan = json.loads((ROOT / "plan.json").read_text())
    items = plan["items"]
    if args.group:
        items = [x for x in items if x["group"] == args.group]
    dests = [x["dest"] for x in items]
    assert len(set(dests)) == len(dests), "duplicate destinations in plan"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    global total_files, total_bytes, done_files, done_bytes
    total_files = len(items)
    total_bytes = sum(int(x["size"]) for x in items)
    have = sum(int(x["size"]) for x in items if Path(x["dest"]).exists() and Path(x["dest"]).stat().st_size == int(x["size"]))
    log(f"download start: {total_files} files, {total_bytes / 1e9:.2f} GB (have {have / 1e9:.2f} GB), workers={args.workers}")
    errors = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, it): it for it in items}
        for fut in cf.as_completed(futs):
            it = futs[fut]
            try:
                st = fut.result()
            except Exception as e:
                log(f"[exc] {it['path']}: {e}")
                st = "fail"
            if st in ("ok", "skip"):
                with lock:
                    done_files += 1
                    done_bytes += int(it["size"])
                now = time.time()
                is_last = done_files >= total_files
                if is_last or (now - _last_log[0] >= 20):
                    _last_log[0] = now
                    el = max(1e-3, now - t0)
                    finished_total = have + done_bytes
                    pct = 100.0 * finished_total / max(1, total_bytes)
                    rate = done_bytes / el
                    remaining = max(0, total_bytes - finished_total)
                    eta_min = remaining / max(1.0, rate) / 60 if rate > 0 else 0
                    log(f"progress {done_files}/{total_files} new files | {finished_total / 1e9:.2f}/{total_bytes / 1e9:.2f} GB ({pct:.1f}%) | {rate / 1e6:.2f} MB/s | ETA {eta_min:.0f} min")
            elif st == "perm":
                errors += 1
                with lock:
                    perm_failed.append(it["path"])
            else:
                errors += 1
                with lock:
                    failed.append(it["path"])
    log(f"download finished: {done_files}/{total_files} new files, {done_bytes / 1e9:.2f} GB, errors={errors}, elapsed={time.time() - t0:.0f}s")
    if perm_failed:
        log("PERMANENT-FAIL: " + "; ".join(perm_failed[:30]))
    if failed:
        log("FAILED: " + "; ".join(failed[:30]))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
