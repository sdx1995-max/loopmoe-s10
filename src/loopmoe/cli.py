"""Command-line chat / one-shot interface for the LoopMoE s10 Dispatcher.

Usage:
  python -m loopmoe.cli ask "What is the remainder when 41 is divided by 2?"
  python -m loopmoe.cli chat
  python scripts/chat.py ask "False and not True and True and False is"

The CLI uses only the winning components: core (92.2% official), tool model +
gated passkey adapter (long context), calc_logic + run_py_multihop adapters,
search tools + TinyBERT reranker, and deterministic symbolic solvers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _auto_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _print_result(result: dict, dec, elapsed: float, show_route: bool = True) -> None:
    print()
    print(f"Answer: {result.get('answer', '')}")
    if show_route:
        tr = result.get("trace") or {}
        parts = [f"model={dec.model_key}", f"mode={dec.mode}", f"reason={dec.reason}"]
        if dec.lora:
            parts.append(f"lora={dec.lora}")
        print("Route : " + " · ".join(parts) + f" · {elapsed:.2f}s")
        if dec.mode == "solver":
            print("Solver: exact symbolic tool (0 VRAM, deterministic)")
        tcs = tr.get("tool_calls") or []
        for tc in tcs:
            obs = str(tc.get("observation", ""))
            if len(obs) > 160:
                obs = obs[:160] + "…"
            print(f"  TOOL {tc.get('tool')}({str(tc.get('arg'))[:90]}) -> {obs}")
        vote = tr.get("vote")
        if vote:
            print(f"  ToT vote: {vote.get('winner')} ({vote.get('votes')}/{vote.get('k', '?')})")
    print()


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="loopmoe", description="LoopMoE s10 Dispatcher CLI")
    ap.add_argument("command", choices=["ask", "chat"], nargs="?", default="chat")
    ap.add_argument("question", nargs="*", help="question for `ask`")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--tot", type=int, default=4, help="ToT samples for CALC logic (0 disables)")
    ap.add_argument("--no-route", action="store_true", help="hide route/tool trace lines")
    ap.add_argument("--json", action="store_true", help="print JSON (ask mode)")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    from loopmoe.dispatcher import Dispatcher, route_instruction
    from loopmoe.tokenizer import BPETokenizer

    device = _auto_device() if args.device == "auto" else args.device
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    disp = Dispatcher(tokenizer=tok, device=device, tot_samples=max(0, int(args.tot)))

    if args.command == "ask":
        question = " ".join(args.question).strip()
        if not question:
            print("usage: loopmoe ask \"<question>\"", file=sys.stderr)
            return 2
        t0 = time.time()
        dec = route_instruction(question, tok)
        result = disp.answer(question, max_new_tokens=args.max_new, decision=dec)
        elapsed = time.time() - t0
        if args.json:
            out = {"answer": result.get("answer", ""), "text": result.get("text", ""),
                   "route": {"model_key": dec.model_key, "lora": dec.lora, "mode": dec.mode, "reason": dec.reason},
                   "elapsed_s": round(elapsed, 3),
                   "tool_calls": (result.get("trace") or {}).get("tool_calls", [])}
            print(json.dumps(out, ensure_ascii=False))
        else:
            _print_result(result, dec, elapsed, show_route=not args.no_route)
        return 0

    # interactive chat
    print("LoopMoE s10 — Neuro-Symbolic Agent System (144.7M, from scratch)")
    print("Commands: /help, /route, /quit")
    show_route = not args.no_route
    while True:
        try:
            q = input("loopmoe> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit", "/q"):
            break
        if q == "/help":
            print("Type a question and press Enter. /route toggles trace lines, /quit exits.")
            continue
        if q == "/route":
            show_route = not show_route
            print(f"route display: {'on' if show_route else 'off'}")
            continue
        t0 = time.time()
        try:
            dec = route_instruction(q, tok)
            result = disp.answer(q, max_new_tokens=args.max_new, decision=dec)
            _print_result(result, dec, time.time() - t0, show_route=show_route)
        except Exception as exc:  # noqa: BLE001
            print(f"error: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
