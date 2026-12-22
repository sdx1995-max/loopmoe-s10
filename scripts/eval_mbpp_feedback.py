"""MBPP execution-guided best-of-N with error feedback.

For each task: sample up to K candidate attempts (temperature > 0 for K > 1).
Each attempt generates a TOOL: RUN_PY(...) call with self-generated asserts;
if the sandbox returns ERROR, the error is fed back and the model retries
(up to max_fix rounds). When the self-tests pass (observation OK) the model
writes the final Answer: <escaped code>. The first candidate whose self-tests
pass is selected (fallback: first candidate). Selected code is then checked
against the hidden MBPP test_list.

Usage: python scripts/eval_mbpp_feedback.py --checkpoint <ckpt> --lora mbpp_code --n 10 --candidates 2
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.adaptive import extract_answer  # noqa: E402
from loopmoe.agent import Agent, AgentConfig, parse_tool_call_text  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.sft import prompt_text  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402
from scripts.eval_mbpp_lora import mbpp_ids  # noqa: E402
from scripts.stress_eval import extract_code  # noqa: E402


def run_attempt(agent: Agent, instr: str, temperature: float, seed: int, max_fix: int = 1):
    """One candidate trajectory. Returns dict(code, self_ok, trace)."""
    cfg = agent.cfg
    cfg.temperature = temperature
    cfg.seed = seed
    context = ""
    self_ok = False
    steps = []
    code = ""
    for attempt in range(max_fix + 1):
        prompt = prompt_text(instr, "tools", context)
        g = agent._generate(prompt, cfg.max_new_tokens, temperature=temperature, seed=seed * 100 + attempt)
        text = g["text"]
        steps.append({"attempt": attempt, "kind": "gen", "text": text[:160]})
        parsed = parse_tool_call_text(text)
        if parsed is not None:
            tname, targ, raw = parsed
            obs = call_tool(tname, targ)
            steps.append({"attempt": attempt, "kind": "tool", "tool": tname, "obs": str(obs)[:120]})
            context = (context + "\n" if context else "") + f"{raw}\nOBSERVATION: {obs}"
            if str(obs).strip() == "OK":
                self_ok = True
                # final answer turn (greedy)
                g2 = agent._generate(prompt_text(instr, "tools", context), cfg.max_new_tokens,
                                     temperature=0.0, seed=seed * 100 + 50 + attempt)
                final_text = g2["text"]
                steps.append({"attempt": attempt, "kind": "final", "text": final_text[:160]})
                code = extract_code(final_text)
                if code:
                    break
            else:
                context += ("\nThe tests failed with the error above. Fix the function and call RUN_PY again "
                            "with the corrected code and asserts.")
                continue
        else:
            final_text = text
            code = extract_code(final_text)
            break
    if not code:
        code = extract_code(context)
    return {"code": code, "self_ok": self_ok, "steps": steps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lora", default="mbpp_code")
    ap.add_argument("--label", default="mbpp_fb")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--max-fix", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _ = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora not in ("none", None) and hasattr(model, "set_lora"):
        model.set_lora(args.lora)
    model.eval()
    agent = Agent(model, tok, AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True,
                                          temperature=0.0, seed=0))
    d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / "mbpp_sanitized_test.parquet")).read().to_pydict()
    rows = []
    ok = 0
    self_ok_count = 0
    for k, i in enumerate(mbpp_ids(args.n, args.seed)):
        prompt = str(d["prompt"][i]).strip()
        tests = list(d["test_list"][i] or [])
        imports = list(d["test_imports"][i] or [])
        instr = f"Write Python code to solve this task:\n{prompt}"
        if tests:
            instr += f"\nExample test:\n{tests[0]}"
        cands = []
        for c in range(args.candidates):
            temp = 0.0 if args.candidates <= 1 else 0.7
            cand = run_attempt(agent, instr, temp, seed=700 + k * 10 + c, max_fix=args.max_fix)
            cands.append(cand)
        chosen = next((c for c in cands if c["self_ok"]), cands[0])
        code = chosen["code"]
        obs = "ERROR: no code"
        if code:
            run_code = code + "\n" + "\n".join(imports) + "\n" + "\n".join(tests) + '\nprint("OK")'
            obs = call_tool("RUN_PY", run_code)
        good = str(obs).strip() == "OK"
        ok += int(good)
        self_ok_count += int(chosen["self_ok"])
        rows.append({"i": i, "ok": good, "self_ok": chosen["self_ok"], "obs": str(obs)[:100],
                     "code": code[:200], "cands": [{"self_ok": c["self_ok"], "code": c["code"][:100]} for c in cands]})
        print(f"[{args.label}] {k + 1}/{args.n} {'OK' if good else 'FAIL'} self_ok={chosen['self_ok']} "
              f"obs={str(obs)[:60]!r}", flush=True)
    print(f"[{args.label}] MBPP {ok}/{args.n} = {ok / args.n:.1%} (self-test passed {self_ok_count}/{args.n})", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "ok": ok, "n": args.n,
                                              "self_ok": self_ok_count, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
