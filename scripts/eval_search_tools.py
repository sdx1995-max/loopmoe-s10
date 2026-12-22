"""Evaluate search-tool calling behaviour of a checkpoint.

Held-out instructions (not from the SFT set) per group:
  1. tool-call turn: instruction + tools block -> does the model emit
     ``TOOL: search_<group>(...)`` for the right tool?
  2. answer turn: instruction + real observation -> does the final answer
     mention the top hit's title tokens?

Usage: python scripts/eval_search_tools.py --checkpoint checkpoints/s10_long8k/latest.pt \
       --label longctx --out reports_s10/eval_search_tools_longctx.json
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
import torch  # noqa: E402

from loopmoe import knowledge as K  # noqa: E402
from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.sft import prompt_text  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

TOOL_RE = re.compile(r"TOOL:\s*(search_[a-z_]+)\(([^)\n]*)\)")

FIXED = {
    "wiki": ["What does Wikipedia say about photosynthesis?", "Look up the Roman Empire in Wikipedia.",
             "Search Wikipedia for black holes.", "Who was Ada Lovelace? Search Wikipedia."],
    "code": ["Search Stack Overflow for python list comprehension.", "How do I reverse a list in python? Check Stack Overflow.",
             "Search code docs for git rebase.", "Look up tar command in the code knowledge base."],
    "science": ["Find scientific papers about CRISPR gene editing.", "What does science say about dark matter?",
                "Search the science corpus for mRNA vaccines.", "search_science(protein folding)"],
    "books": ["Find books about Moby Dick.", "Search the books library for Shakespeare sonnets.",
              "Which book covers the French Revolution? Search the books.", "search_books(Pride and Prejudice)"],
    "general_qa": ["Ask the general Q&A: why is the sky blue", "Search general questions for how do vaccines work.",
                   "What do people say about intermittent fasting? Search the Q&A.", "search_general_qa(sleep and memory)"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="model")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--lora", default=None, help="LoRA adapter to activate (or 'none')")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    model, _state = load_model(args.checkpoint, device=args.device, use_ema=True)
    if args.lora is not None and hasattr(model, "set_lora"):
        model.set_lora(None if args.lora == "none" else args.lora)
    model.eval()
    agent = Agent(model, tok, AgentConfig(max_new_tokens=args.max_new, temperature=0.0))
    out = {}
    total_ok = 0
    total_n = 0
    for group, instrs in FIXED.items():
        tool_name = f"search_{group}"
        ok_call = 0
        ok_ans = 0
        details = []
        for instr in instrs:
            prompt = prompt_text(instr, "tools")
            g = agent._generate(prompt, args.max_new, temperature=0.0)
            text = g["text"]
            m = TOOL_RE.search(text)
            called = m.group(1) if m else None
            query = (m.group(2).strip() if m else "")
            good = bool(m and called == tool_name)
            ok_call += int(good)
            details.append({"instr": instr, "out": text.strip()[:120], "tool": called, "ok": good})
            # answer turn using the real observation for the emitted query (or the instruction query)
            q = query or str(instr)
            obs = K.search_tool(group, q, k=args.k)
            if obs.startswith("ERROR") or obs.startswith("No results"):
                continue
            compact = obs if len(obs) <= 420 else obs[:420].rsplit(" ", 1)[0] + " …"
            ctx = f"TOOL: {tool_name}({q})\nOBSERVATION: {compact}"
            prompt2 = prompt_text(instr, "tools", ctx)
            g2 = agent._generate(prompt2, args.max_new, temperature=0.0)
            a2 = g2["text"].strip()
            # title overlap check
            first = compact.splitlines()[0]
            mm = re.match(r"1\.\s*\[[^\]]*\]\s*(.*?)\s+—", first)
            title = mm.group(1) if mm else ""
            twords = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", title)][:3]
            ans_ok = bool(a2.startswith("Answer:") and (not twords or any(w in a2.lower() for w in twords)))
            ok_ans += int(ans_ok)
            details[-1]["answer"] = a2[:120]
            details[-1]["answer_ok"] = ans_ok
        out[group] = {"call_ok": ok_call, "n": len(instrs), "answer_ok": ok_ans, "details": details}
        total_ok += ok_call
        total_n += len(instrs)
        print(f"[{args.label}] {group:11s} tool_call {ok_call}/{len(instrs)} | answer {ok_ans}/{len(instrs)}", flush=True)
    out["overall"] = {"tool_call_ok": total_ok, "n": total_n, "acc": total_ok / max(1, total_n)}
    print(f"[{args.label}] OVERALL tool_call {total_ok}/{total_n} = {total_ok / max(1, total_n):.1%}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"label": args.label, "checkpoint": args.checkpoint, **out}, indent=1))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
