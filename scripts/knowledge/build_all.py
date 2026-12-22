"""Run build_db.py concurrently for several knowledge groups (separate DBs)."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = Path("F:/knowledge/logs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["wiki", "code", "science", "books", "general_qa"])
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    PY = sys.executable
    procs = {}
    for g in args.groups:
        logf = open(LOGS / f"build_{g}.log", "a", encoding="utf-8")
        p = subprocess.Popen([PY, "-X", "utf8", "scripts/knowledge/build_db.py", "--group", g],
                             cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
        procs[g] = (p, logf)
        print(f"started build {g} pid={p.pid}", flush=True)
    rc = 0
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(15)
    for g, (p, logf) in procs.items():
        logf.close()
        tail = (LOGS / f"build_{g}.log").read_text(encoding="utf-8", errors="ignore").splitlines()[-1:]
        print(f"group {g} rc={p.returncode}: {tail[0] if tail else ''}", flush=True)
        if p.returncode:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
