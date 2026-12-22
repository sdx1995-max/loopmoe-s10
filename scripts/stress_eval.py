"""Stress-test the full system (Dispatcher + ToT + Scratchpad + LoRAs) on
public benchmarks: GSM8K (subset), BBH (4 tasks subset), MBPP (subset).

Collects every failure into data/hardneg/hardneg_all.jsonl for hard-negative GRPO.

Usage: python scripts/stress_eval.py --label after --out reports_s10/stress_after.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer, normalize_answer  # noqa: E402
from loopmoe.agent import Agent, AgentConfig, _answer_span  # noqa: E402
from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.eval import numeric_match  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402


def gold_gsm8k(ans: str) -> str:
    m = re.search(r"####\s*([\-0-9.,]+)", str(ans))
    return m.group(1).replace(",", "").strip() if m else ""


def canon_bool(text: str) -> str:
    """Normalise a True/False answer (handles 'Answer: true', '#### False', prose)."""
    s = str(text or "").strip().lower()
    m = re.findall(r"\b(true|false)\b", s)
    if m:
        return m[-1]
    return normalize_answer(s)


def canon_choice(text: str) -> str:
    """Normalise an (A)/(B)/(C) multiple-choice answer."""
    s = str(text or "").strip()
    m = re.findall(r"\(([A-Ea-e])\)", s)
    if m:
        return m[-1].upper()
    m = re.findall(r"\b([A-Ea-e])\b", s)
    if m:
        return m[-1].upper()
    return normalize_answer(s).upper()


def extract_code(text: str) -> str:
    """Pull the Python code out of the agent's final text (single- or multi-line)."""
    text = str(text or "")
    # 1) after the last Answer: marker (multi-line allowed)
    idx = text.lower().rfind("answer:")
    raw = text[idx + len("answer:"):] if idx >= 0 else ""
    if not raw.strip():
        fences = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
        raw = fences[-1] if fences else text
    raw = raw.strip()
    raw = re.sub(r"^```(?:python)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    # tool lines escape newlines as literal \n
    if "\\n" in raw and "\n" not in raw:
        raw = raw.replace("\\n", "\n")
    # drop any trailing explanation lines after the code block if fences were absent
    return raw.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="before")
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "stress_before.json"))
    ap.add_argument("--gsm8k-n", type=int, default=40)
    ap.add_argument("--bbh-n", type=int, default=15, help="per BBH task")
    ap.add_argument("--mbpp-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--collect", default=str(ROOT / "data" / "hardneg" / "hardneg_all.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    disp = Dispatcher(tokenizer=tok, device=args.device, tot_samples=4)
    report = {"suites": {}, "routes": {}}
    failures = []
    t0 = time.time()

    def note_route(dec):
        report["routes"][dec.reason] = report["routes"].get(dec.reason, 0) + 1

    # ---------------- GSM8K
    pf = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "test.parquet"))
    data = pf.read().to_pydict()
    idx = list(range(len(data["question"])))
    rng.shuffle(idx)
    ok = n = 0
    for i in idx[: args.gsm8k_n]:
        q = str(data["question"][i]).strip().replace("\n", " ")
        gold = gold_gsm8k(data["answer"][i])
        dec = route_instruction(q, tok)
        note_route(dec)
        r = disp.answer(q, max_new_tokens=256, decision=dec)
        pred = str(r.get("answer", ""))
        good = numeric_match(pred, gold) or exact_match(pred, gold)
        n += 1; ok += int(good)
        if not good:
            failures.append({"source": "gsm8k", "instruction": q, "gold": gold, "kind": "numeric", "pred": pred[:60],
                             "route": dec.reason, "lora": dec.lora})
    report["suites"]["gsm8k"] = {"ok": ok, "n": n, "acc": ok / max(1, n)}
    print(f"[stress:{args.label}] GSM8K {ok}/{n} = {ok / max(1, n):.1%}", flush=True)

    # ---------------- BBH
    bbh_tasks = ["boolean_expressions", "object_counting", "multistep_arithmetic_two", "logical_deduction_three_objects"]
    tot_ok = tot_n = 0
    for tname in bbh_tasks:
        pf = pq.ParquetFile(str(ROOT / "downloads" / "stress" / f"bbh_{tname}.parquet"))
        d = pf.read().to_pydict()
        ids = list(range(len(d["input"])))
        rng.shuffle(ids)
        ok = n = 0
        for i in ids[: args.bbh_n]:
            q = str(d["input"][i]).strip().replace("\n", " ")
            gold = str(d["target"][i]).strip()
            dec = route_instruction(q, tok)
            note_route(dec)
            r = disp.answer(q, max_new_tokens=200, decision=dec)
            pred = str(r.get("answer", ""))
            if tname == "boolean_expressions":
                good = canon_bool(pred) == canon_bool(gold)
            elif tname == "logical_deduction_three_objects":
                good = canon_choice(pred) == canon_choice(gold)
            else:
                good = exact_match(pred, gold) or numeric_match(pred, gold)
            n += 1; ok += int(good)
            if not good:
                failures.append({"source": f"bbh_{tname}", "instruction": q, "gold": gold, "kind": "exact", "pred": pred[:60],
                                 "route": dec.reason, "lora": dec.lora})
        report["suites"][f"bbh_{tname}"] = {"ok": ok, "n": n, "acc": ok / max(1, n)}
        tot_ok += ok; tot_n += n
        print(f"[stress:{args.label}] BBH {tname:32s} {ok}/{n} = {ok / max(1, n):.1%}", flush=True)
    report["suites"]["bbh_all"] = {"ok": tot_ok, "n": tot_n, "acc": tot_ok / max(1, tot_n)}

    # ---------------- MBPP (sanitized test; agent executes candidate code in RUN_PY)
    pf = pq.ParquetFile(str(ROOT / "downloads" / "stress" / "mbpp_sanitized_test.parquet"))
    d = pf.read().to_pydict()
    ids = list(range(len(d["prompt"])))
    rng.shuffle(ids)
    ok = n = 0
    for i in ids[: args.mbpp_n]:
        prompt = str(d["prompt"][i]).strip()
        tests = list(d["test_list"][i] or [])
        imports = list(d["test_imports"][i] or [])
        instr = f"Write Python code to solve this task:\n{prompt}"
        if tests:
            instr += f"\nExample test:\n{tests[0]}"
        dec = route_instruction(instr, tok)
        note_route(dec)
        r = disp.answer(instr, max_new_tokens=256, decision=dec)
        code = extract_code(str(r.get("text", "")) or str(r.get("answer", "")))
        obs = "ERROR: no code"
        if code:
            run_code = code + "\n" + "\n".join(imports) + "\n" + "\n".join(tests) + '\nprint("OK")'
            obs = call_tool("RUN_PY", run_code)
        good = (str(obs).strip() == "OK")
        n += 1; ok += int(good)
        if not good:
            failures.append({"source": "mbpp", "instruction": instr, "gold": "; ".join(tests)[:600], "kind": "code",
                             "pred": str(r.get("answer", ""))[:60], "route": dec.reason, "lora": dec.lora})
    report["suites"]["mbpp"] = {"ok": ok, "n": n, "acc": ok / max(1, n)}
    print(f"[stress:{args.label}] MBPP {ok}/{n} = {ok / max(1, n):.1%}", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    report["failures"] = len(failures)
    Path(args.out).write_text(json.dumps(report, indent=1))
    cp = Path(args.collect)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with cp.open("a", encoding="utf-8") as fh:
        for f in failures:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    print(f"[stress:{args.label}] failures collected: {len(failures)} -> {cp} | elapsed {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
