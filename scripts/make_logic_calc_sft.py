"""Generate SFT examples that route logic_mod / logic_bool / logic_truth to CALC.

For every scenario two examples are emitted (tool-call turn + answer turn) in
the existing SFT format, using the real CALC tool for the observation:
  logic_mod:   "What is the remainder when A is divided by B?" -> TOOL: CALC(A % B)
  logic_bool:  "Evaluate the Boolean expression E when A=1, B=0." ->
               TOOL: CALC(bool: A=1,B=0; E)
  logic_truth: "Make a truth table for F = E with variables A, B." ->
               TOOL: CALC(table: A,B; E)

Replay examples from the search-tool SFT set are mixed in to keep tool use and
format intact.  Output: data/sft/logic_calc_sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loopmoe.synthetic import logic_gen  # noqa: E402
from loopmoe.tools import calc  # noqa: E402


def parse_task(cat: str, instr: str, resp: str):
    if cat == "logic_mod":
        m = re.search(r"remainder when (\d+) is divided by (\d+)", instr)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        arg = f"{a} % {b}"
        gold = re.search(r"####\s*(-?\d+)", resp).group(1)
        final = "#### {obs}"
    elif cat == "logic_bool":
        m = re.search(r"expression (.+) when ([A-Z] = [01](?:, [A-Z] = [01])*)\.", instr)
        if not m:
            return None
        expr, assign = m.group(1), m.group(2)
        arg = f"bool: {assign.replace(' ', '')}; {expr}"
        gold = re.search(r"####\s*([01])", resp).group(1)
        final = "#### {obs}"
    else:
        m = re.search(r"F = (.+) with variables ([A-D](?:, [A-D])*)\.", instr)
        if not m:
            return None
        expr, vars_ = m.group(1), m.group(2)
        arg = f"table: {vars_}; {expr}"
        gold = re.search(r"Answer:\s*([01]+)", resp).group(1)
        final = "Answer: {obs}"
    obs = calc.evaluate(arg)
    if obs != gold:
        return None
    return arg, obs, final


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "logic_calc_sft.jsonl"))
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--mod", type=int, default=100)
    ap.add_argument("--boolean", dest="boolean", type=int, default=70)
    ap.add_argument("--truth", type=int, default=70)
    ap.add_argument("--replay", type=int, default=500,
                    help="replay examples sampled from data/sft/search_tools_sft.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    examples = []
    stats = {}
    counts = {"logic_mod": args.mod, "logic_bool": args.boolean, "logic_truth": args.truth}
    diffs = ["easy", "medium", "hard"]
    for cat, n in counts.items():
        made = 0
        tries = 0
        while made < n and tries < n * 20:
            tries += 1
            diff = diffs[made % 3]
            task = logic_gen.generate(cat, diff, rng)
            parsed = parse_task(cat, task["instruction"], task["response"])
            if parsed is None:
                continue
            arg, obs, final_t = parsed
            instr = task["instruction"].replace("\n", " ").strip()
            call_line = f"TOOL: CALC({arg})"
            examples.append({
                "instruction": instr, "prompt_kind": "tools", "context": "",
                "response": call_line, "category": f"tool_calc_{cat}", "domain": "logic",
                "source": "logic_calc_tool_call",
            })
            examples.append({
                "instruction": instr, "prompt_kind": "tools",
                "context": f"{call_line}\nOBSERVATION: {obs}",
                "response": final_t.format(obs=obs), "category": f"tool_calc_{cat}_answer",
                "domain": "logic", "source": "logic_calc_tool_answer",
            })
            made += 1
        stats[cat] = made
        print(f"[logic-sft] {cat}: {made} scenarios ({tries} attempts)", flush=True)
    if args.replay:
        p = ROOT / "data" / "sft" / "search_tools_sft.jsonl"
        rep = []
        if p.exists():
            rep = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            rng.shuffle(rep)
            rep = rep[: args.replay]
            examples.extend(rep)
        print(f"[logic-sft] replay mixed: {len(rep)}", flush=True)
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[logic-sft] wrote {len(examples)} examples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
