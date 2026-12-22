"""Build tool-use SFT data from MBPP train/validation/prompt splits.

Each task becomes two examples:
  1. TOOL: RUN_PY(<escaped code>; <asserts>; print("OK"))   (literal \\n escapes)
  2. Answer: <escaped function code>  with the tool call + OBSERVATION: OK in context

Only tasks whose canonical solution + asserts run to OK in the RUN_PY sandbox
are kept.  Output: data/sft/mbpp_sft.jsonl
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

from loopmoe.tools import call_tool  # noqa: E402


def _load_sanitized():
    rows = []
    for fn in ("mbpp_sanitized_train.parquet", "mbpp_sanitized_validation.parquet", "mbpp_sanitized_prompt.parquet"):
        d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / fn)).read().to_pydict()
        for i in range(len(d["prompt"])):
            rows.append({
                "id": int(d["task_id"][i]), "prompt": str(d["prompt"][i]).strip(), "kind": "sanitized",
                "code": str(d["code"][i]), "tests": [str(x) for x in (d["test_list"][i] or [])],
                "imports": [str(x) for x in (d["test_imports"][i] or [])], "setup": "",
            })
    return rows


def _load_full():
    rows = []
    for fn in ("mbpp_full_train.parquet", "mbpp_full_validation.parquet", "mbpp_full_prompt.parquet"):
        d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / fn)).read().to_pydict()
        for i in range(len(d["text"])):
            rows.append({
                "id": int(d["task_id"][i]), "prompt": str(d["text"][i]).strip(), "kind": "full",
                "code": str(d["code"][i]), "tests": [str(x) for x in (d["test_list"][i] or [])],
                "imports": [], "setup": str(d["test_setup_code"][i] or ""),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "mbpp_sft.jsonl"))
    args = ap.parse_args()
    san = {r["id"]: r for r in _load_sanitized()}
    full = {r["id"]: r for r in _load_full()}
    all_ids = sorted(set(san) | set(full))
    examples = []
    kept = 0
    reasons = {"backslash": 0, "class": 0, "run_error": 0, "too_long": 0}
    for tid in all_ids:
        r = san.get(tid) or full.get(tid)
        code = r["code"].replace("\r\n", "\n").strip("\n")
        tests = r["tests"]
        if not code or not tests:
            continue
        if "\\" in code:
            reasons["backslash"] += 1
            continue
        if re.search(r"^\s*class\s", code, flags=re.M):
            reasons["class"] += 1
            continue
        setup = r["setup"].strip()
        parts = [code]
        if setup:
            parts.append(setup)
        if r["imports"]:
            parts.extend(r["imports"])
        parts.extend(tests)
        run_code = "\n".join(parts) + '\nprint("OK")'
        if len(run_code) > 1900:
            reasons["too_long"] += 1
            continue
        obs = call_tool("RUN_PY", run_code)
        if str(obs).strip() != "OK":
            reasons["run_error"] += 1
            continue
        esc_full = run_code.replace("\n", "\\n")
        esc_code = code.replace("\n", "\\n")
        instr = f"Write Python code to solve this task:\n{r['prompt']}"
        if tests:
            instr += f"\nExample test:\n{tests[0]}"
        call = f"TOOL: RUN_PY({esc_full})"
        examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                         "category": "mbpp_tool", "domain": "code", "source": f"mbpp_{r['kind']}_tool"})
        examples.append({"instruction": instr, "prompt_kind": "tools", "context": f"{call}\nOBSERVATION: OK",
                         "response": f"Answer: {esc_code}", "category": "mbpp_answer", "domain": "code",
                         "source": f"mbpp_{r['kind']}_answer"})
        kept += 1
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[mbpp-sft] tasks_kept={kept}/{len(all_ids)} examples={len(examples)} skipped={reasons} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
