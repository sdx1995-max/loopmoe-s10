"""Generate SFT examples for RUN_PY (sandbox) + multi-hop error recovery.

Scenario types:
  A. logic_knights -> TOOL: RUN_PY(<one-line brute force>) -> OBSERVATION: [...]
     -> final "Answer: <Name is a knight; ...>."   (120 scenarios)
  B. error recovery: first RUN_PY has a SyntaxError/NameError/ZeroDivisionError,
     the model reads OBSERVATION: ERROR: ... and retries (2 or 3 hops). (70)
  C. Python output prediction: "What is the output of this Python program?" ->
     TOOL: RUN_PY(<code>) -> Answer: <stdout>. (70)
  D. replay from search_tools_sft / logic_calc_sft. (350)

Output: data/sft/runpy_sft.jsonl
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
from loopmoe.tools import call_tool  # noqa: E402

NAMES = logic_gen.NAMES
SAID_RE = re.compile(r'(\w+) says: "([^"]+)"')


def parse_knights(instr: str):
    m = re.search(r"always lie\. (.+) Who is a knight and who is a knave\?", instr)
    if not m:
        return None
    said = m.group(1)
    stmts = SAID_RE.findall(said)
    if not stmts:
        return None
    names = []
    for sp, _ in stmts:
        if sp not in names:
            names.append(sp)
    conds = []
    for sp, text in stmts:
        text = text.strip().rstrip(".")
        m1 = re.fullmatch(r"(\w+) is a knight", text)
        m2 = re.fullmatch(r"(\w+) is a knave", text)
        m3 = re.fullmatch(r"(\w+) and (\w+) are the same type", text)
        if m1:
            conds.append(f"(({sp}==1)==({m1.group(1)}==1))")
        elif m2:
            conds.append(f"(({sp}==1)==({m2.group(1)}==0))")
        elif m3:
            conds.append(f"(({sp}==1)==({m3.group(1)}=={m3.group(2)}))")
        else:
            return None
    # ensure every name in statements is quantified
    for c in conds:
        for nm in names:
            pass
    code = (
        "print([" + "(" + ",".join(names) + ") "
        + " ".join(f"for {nm} in (0,1)" for nm in names)
        + " if " + " and ".join(conds) + "])"
    )
    return names, code


def knights_examples(rng: random.Random, n: int):
    examples = []
    made = 0
    tries = 0
    diffs = ["easy", "medium", "hard"]
    while made < n and tries < n * 10:
        tries += 1
        diff = diffs[made % 3]
        task = logic_gen.generate("logic_knights", diff, rng)
        parsed = parse_knights(task["instruction"])
        if not parsed:
            continue
        names, code = parsed
        obs = call_tool("RUN_PY", code)
        if obs.startswith("ERROR") or not obs.startswith("["):
            continue
        # verify the single solution matches the gold answer
        try:
            sols = eval(obs, {"__builtins__": {}})  # noqa: S307 - our own trusted output
        except Exception:
            continue
        if len(sols) != 1:
            continue
        sol = sols[0]
        ans = "; ".join(f"{nm} is a {'knight' if v else 'knave'}" for nm, v in zip(names, sol)) + "."
        gold_m = re.search(r"Answer:\s*(.+)$", task["response"], re.MULTILINE)
        if not gold_m or gold_m.group(1).strip() != ans:
            continue
        instr = task["instruction"].replace("\n", " ").strip()
        call = f"TOOL: RUN_PY({code})"
        examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                         "category": "tool_runpy_knights", "domain": "logic", "source": "runpy_knights_call"})
        examples.append({"instruction": instr, "prompt_kind": "tools",
                         "context": f"{call}\nOBSERVATION: {obs}", "response": f"Answer: {ans}",
                         "category": "tool_runpy_knights_answer", "domain": "logic", "source": "runpy_knights_answer"})
        made += 1
    return examples, made


def error_examples(rng: random.Random, n: int):
    """2-hop / 3-hop error recovery on arithmetic-computation tasks."""
    examples = []
    for i in range(n):
        kind = i % 4
        a = rng.randint(5, 25)
        b = rng.randint(2, 9)
        if kind == 0:
            q = f"Compute the sum of squares from 1 to {a}."
            good = f"print(sum(x*x for x in range(1, {a + 1})))"
            bad = f"print(sum(x*x for x in range(1, {a + 1}))"  # SyntaxError missing )
        elif kind == 1:
            q = f"What is the product of all integers from 1 to {b}?"
            good = f"print(__import__('math').prod(range(1, {b + 1})))" if False else None
            good = "print(" + "*".join(str(x) for x in range(1, b + 1)) + ")"
            bad = good + " + z"  # NameError
        elif kind == 2:
            q = f"How many integers from 1 to {a * 3} are divisible by {b}?"
            good = f"print(sum(1 for x in range(1, {a * 3 + 1}) if x % {b} == 0))"
            bad = good[:-1] + f" / 0)"  # ZeroDivisionError
        else:
            q = f"Compute {a} * {b} + {a}."
            good = f"print({a} * {b} + {a})"
            bad = f"print([1,2][{rng.randint(5, 9)}])"  # IndexError
        obs_bad = call_tool("RUN_PY", bad)
        if not obs_bad.startswith("ERROR"):
            continue
        obs_good = call_tool("RUN_PY", good)
        if obs_good.startswith("ERROR"):
            continue
        call_bad = f"TOOL: RUN_PY({bad})"
        call_good = f"TOOL: RUN_PY({good})"
        # tool-call turn 1 (bad attempt)
        examples.append({"instruction": q, "prompt_kind": "tools", "context": "", "response": call_bad,
                         "category": "tool_runpy_error_hop1", "domain": "logic", "source": "runpy_error_hop1"})
        # retry turn after error
        examples.append({"instruction": q, "prompt_kind": "tools",
                         "context": f"{call_bad}\nOBSERVATION: {obs_bad}", "response": call_good,
                         "category": "tool_runpy_error_hop2", "domain": "logic", "source": "runpy_error_hop2"})
        # final answer after success
        examples.append({"instruction": q, "prompt_kind": "tools",
                         "context": f"{call_bad}\nOBSERVATION: {obs_bad}\n{call_good}\nOBSERVATION: {obs_good}",
                         "response": f"#### {obs_good}",
                         "category": "tool_runpy_error_final", "domain": "logic", "source": "runpy_error_final"})
        if i % 3 == 0:
            # add a 3-hop variant: another bad retry then the good one
            bad2 = good[:-1] + ")" if False else f"print({a} + )"
            obs_bad2 = call_tool("RUN_PY", bad2)
            if obs_bad2.startswith("ERROR"):
                call_bad2 = f"TOOL: RUN_PY({bad2})"
                examples.append({"instruction": q, "prompt_kind": "tools",
                                 "context": f"{call_bad}\nOBSERVATION: {obs_bad}\n{call_good}\nOBSERVATION: {obs_bad2}",
                                 "response": call_good, "category": "tool_runpy_error_hop3",
                                 "domain": "logic", "source": "runpy_error_hop3"})
    return examples


def py_output_examples(rng: random.Random, n: int):
    examples = []
    for i in range(n):
        kind = i % 5
        k = rng.randint(3, 12)
        if kind == 0:
            code = f"x = [i*i for i in range({k})]; print(sum(x))"
            out = str(sum(i * i for i in range(k)))
        elif kind == 1:
            code = f"print({k} * {k + 1} // 2)"
            out = str(k * (k + 1) // 2)
        elif kind == 2:
            code = f"s = 0; [s := s + i for i in range({k + 2})]; print(s)"
            out = str(sum(range(k + 2)))
        elif kind == 3:
            code = f"print(len([i for i in range(1, {k * 2 + 1}) if i % 3 == 0]))"
            out = str(sum(1 for i in range(1, k * 2 + 1) if i % 3 == 0))
        else:
            code = f"print('-'.join(str(i) for i in range({k}, {k + 3})))"
            out = "-".join(str(i) for i in range(k, k + 3))
        obs = call_tool("RUN_PY", code)
        if obs.startswith("ERROR"):
            continue
        instr = f"What is the output of this Python program?\n```python\n{code}\n```".replace("\n", " ")
        call = f"TOOL: RUN_PY({code})"
        examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                         "category": "tool_runpy_output", "domain": "code", "source": "runpy_output_call"})
        examples.append({"instruction": instr, "prompt_kind": "tools",
                         "context": f"{call}\nOBSERVATION: {obs}", "response": f"Answer: {out}",
                         "category": "tool_runpy_output_answer", "domain": "code", "source": "runpy_output_answer"})
    return examples


def knights_helper_examples(rng: random.Random, n: int):
    """Clean solve_knights(...) helper examples: model copies the statements."""
    examples = []
    made = 0
    tries = 0
    diffs = ["easy", "medium", "hard"]
    while made < n and tries < n * 10:
        tries += 1
        diff = diffs[made % 3]
        task = logic_gen.generate("logic_knights", diff, rng)
        m = re.search(r"always lie\. (.+) Who is a knight and who is a knave\?", task["instruction"])
        if not m:
            continue
        stmts = SAID_RE.findall(m.group(1))
        if not stmts:
            continue
        said = m.group(1).strip()
        if "'" in said:
            continue
        code = f"solve_knights('{said}')"
        obs = call_tool("RUN_PY", code)
        gold = re.search(r"Answer:\s*(.+)$", task["response"], re.MULTILINE).group(1).strip()
        if obs != gold:
            continue
        instr = task["instruction"].replace("\n", " ").strip()
        call = f"TOOL: RUN_PY({code})"
        examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                         "category": "tool_runpy_knights", "domain": "logic", "source": "runpy_knights_helper_call"})
        examples.append({"instruction": instr, "prompt_kind": "tools",
                         "context": f"{call}\nOBSERVATION: {obs}", "response": f"Answer: {obs}",
                         "category": "tool_runpy_knights_answer", "domain": "logic", "source": "runpy_knights_helper_answer"})
        made += 1
    return examples, made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "runpy_sft.jsonl"))
    ap.add_argument("--out-v2", default=str(ROOT / "data" / "sft" / "runpy_sft_v2.jsonl"))
    ap.add_argument("--seed", type=int, default=7373)
    ap.add_argument("--knights", type=int, default=120)
    ap.add_argument("--helper-knights", type=int, default=100)
    ap.add_argument("--errors", type=int, default=70)
    ap.add_argument("--pyout", type=int, default=70)
    ap.add_argument("--replay", type=int, default=350)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.helper_knights and args.helper_knights > 0:
        hex_, made_h = knights_helper_examples(rng, args.helper_knights)
        old_path = ROOT / "data" / "sft" / "runpy_sft.jsonl"
        old_keep = []
        if old_path.exists():
            for l in old_path.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                ex = json.loads(l)
                if "knights" in str(ex.get("category", "")):
                    continue
                old_keep.append(ex)
        v2 = hex_ + old_keep
        out2 = Path(args.out_v2)
        with out2.open("w", encoding="utf-8") as fh:
            for ex in v2:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"[runpy-sft v2] helper_knights={made_h} ({len(hex_)} ex) + old_keep={len(old_keep)} total={len(v2)} -> {out2}")
        return 0
    kex, made_k = knights_examples(rng, args.knights)
    eex = error_examples(rng, args.errors)
    pex = py_output_examples(rng, args.pyout)
    replay = []
    if args.replay:
        pool = []
        for name in ("search_tools_sft.jsonl", "logic_calc_sft.jsonl"):
            p = ROOT / "data" / "sft" / name
            if p.exists():
                pool += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(pool)
        replay = pool[: args.replay]
    all_ex = kex + eex + pex + replay
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for ex in all_ex:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[runpy-sft] knights={made_k} ({len(kex)} ex) errors={len(eex)} pyout={len(pex)} replay={len(replay)} total={len(all_ex)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
