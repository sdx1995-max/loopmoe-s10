"""Build tool-use SFT data from the GSM8K *train* split.

For every problem whose solution annotations <<expr=val>> form a valid
arithmetic chain ending at the gold answer, emit two tool-use examples:
  1. TOOL: RUN_PY(a0 = ...; a1 = ...; print(a1))
  2. Answer: <gold>  (with the tool call + OBSERVATION in context)

Output: data/sft/gsm8k_sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pyarrow.parquet as pq  # noqa: E402

_ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_GOLD = re.compile(r"####\s*([\-0-9.,]+)")
_EXPR_OK = re.compile(r"^[\d\s+\-*/().%]+$")


def _clean_num(s: str) -> str:
    return str(s).strip().replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")


def _fmt(v) -> str:
    if isinstance(v, float) and abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    if isinstance(v, float):
        return repr(round(v, 6))
    return str(v)


def _run_chain(exprs: list[str]):
    env = {}
    for i, e in enumerate(exprs):
        try:
            v = eval(e, {"__builtins__": {}}, env)  # noqa: S307 - regex-validated arithmetic only
        except Exception:
            return None
        if not isinstance(v, (int, float)):
            return None
        env[f"a{i}"] = v
    return env[f"a{len(exprs) - 1}"]


def _build_program(anns: list[tuple[str, str]]):
    exprs_raw = []
    vals_raw = []
    for expr, val in anns:
        e = re.sub(r"\s+", " ", expr).strip().replace(",", "")
        v = _clean_num(val)
        if not e or not _EXPR_OK.match(e) or not v:
            return None
        exprs_raw.append(e)
        vals_raw.append(v)
    # variant 1: substitute previous annotation values with variables
    exprs_sub: list[str] = []
    for i, e in enumerate(exprs_raw):
        cur = e
        for j in range(i - 1, -1, -1):
            vj = vals_raw[j]
            try:
                float(vj)
            except ValueError:
                continue
            pat = re.compile(r"(?<![\d.])" + re.escape(vj) + r"(?![\d.])")
            cur = pat.sub(f"a{j}", cur)
        exprs_sub.append(cur)
    for exprs in (exprs_sub, exprs_raw):
        val = _run_chain(exprs)
        if val is None:
            continue
        return exprs, val
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "downloads" / "gsm8k" / "train.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "gsm8k_sft.jsonl"))
    ap.add_argument("--max-examples", type=int, default=0)
    args = ap.parse_args()
    d = pq.ParquetFile(args.train).read().to_pydict()
    rows = []
    kept = 0
    skipped = 0
    for q, a in zip(d["question"], d["answer"]):
        q1 = " ".join(str(q).split())
        m = _GOLD.search(str(a))
        if not m or not q1:
            skipped += 1
            continue
        gold = _clean_num(m.group(1))
        try:
            gold_f = float(gold)
        except ValueError:
            skipped += 1
            continue
        anns = [(x.group(1), x.group(2)) for x in _ANN.finditer(str(a))]
        if not anns:
            skipped += 1
            continue
        built = _build_program(anns)
        if built is None:
            skipped += 1
            continue
        exprs, val = built
        if abs(float(val) - gold_f) > 1e-6:
            skipped += 1
            continue
        if isinstance(val, float) and abs(val - round(val)) < 1e-9:
            code = "; ".join(f"a{i} = {e}" for i, e in enumerate(exprs)) + f"; print(int(a{len(exprs) - 1}))"
        else:
            code = "; ".join(f"a{i} = {e}" for i, e in enumerate(exprs)) + f"; print(a{len(exprs) - 1})"
        if "\n" in code or len(code) > 1900:
            skipped += 1
            continue
        call = f"TOOL: RUN_PY({code})"
        rows.append({"instruction": q1, "prompt_kind": "tools", "context": "", "response": call,
                     "category": "gsm8k_tool", "domain": "math", "source": "gsm8k_train_program"})
        rows.append({"instruction": q1, "prompt_kind": "tools", "context": f"{call}\nOBSERVATION: {gold}",
                     "response": f"Answer: {gold}", "category": "gsm8k_answer", "domain": "math",
                     "source": "gsm8k_train_answer"})
        kept += 1
        if args.max_examples and kept >= args.max_examples:
            break
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[gsm8k-sft] problems={kept} examples={len(rows)} skipped={skipped} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
