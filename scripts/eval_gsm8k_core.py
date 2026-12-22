"""GSM8K core baseline (Dispatcher direct, plain prompt) on the seed-2027 subset."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.adaptive import exact_match  # noqa: E402
from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.eval import numeric_match  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def gold_gsm8k(ans: str) -> str:
    m = re.search(r"####\s*([\-0-9.,]+)", str(ans))
    return m.group(1).replace(",", "").strip() if m else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--label", default="core")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    disp = Dispatcher(tokenizer=tok, device=args.device, tot_samples=0)
    d = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "test.parquet")).read().to_pydict()
    idx = list(range(len(d["question"])))
    rng.shuffle(idx)
    ok = 0
    rows = []
    for k, i in enumerate(idx[: args.n]):
        q = str(d["question"][i]).strip().replace("\n", " ")
        gold = gold_gsm8k(d["answer"][i])
        dec = route_instruction(q, tok)
        r = disp.answer(q, max_new_tokens=args.max_new, decision=dec)
        pred = str(r.get("answer", ""))
        good = numeric_match(pred, gold) or exact_match(pred, gold)
        ok += int(good)
        rows.append({"i": i, "ok": good, "gold": gold, "pred": pred[:60], "route": dec.reason})
        if (k + 1) % 20 == 0:
            print(f"[{args.label}] {k + 1}/{args.n} ok={ok} ({ok / (k + 1):.1%})", flush=True)
    print(f"[{args.label}] GSM8K {ok}/{args.n} = {ok / args.n:.1%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "ok": ok, "n": args.n, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
