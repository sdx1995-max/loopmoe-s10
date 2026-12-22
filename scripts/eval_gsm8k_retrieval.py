"""GSM8K retrieval few-shot evaluation.

Retrieves k solved GSM8K *train* problems (BM25 over question text) and puts
their natural-language solutions in the prompt as exemplars.

Usage: python scripts/eval_gsm8k_retrieval.py --n 40 --k 2 --model core
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer  # noqa: E402
from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.dispatcher import Dispatcher, RouteDecision  # noqa: E402
from loopmoe.eval import numeric_match  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

_ANN = re.compile(r"<<[^<>]*>>")
_WORD = re.compile(r"[a-z0-9]+")


def gold_gsm8k(ans: str) -> str:
    m = re.search(r"####\s*([\-0-9.,]+)", str(ans))
    return m.group(1).replace(",", "").strip() if m else ""


def clean_solution(ans: str) -> str:
    s = _ANN.sub("", str(ans))
    s = " ".join(s.split())
    return s


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = []
        self.lens = []
        df = Counter()
        for d in docs:
            toks = _WORD.findall(d.lower())
            tf = Counter(toks)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            df.update(tf.keys())
        self.n = len(docs)
        self.avgdl = sum(self.lens) / max(1, self.n)
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings = {}
        for i, tf in enumerate(self.tfs):
            for t, c in tf.items():
                self.postings.setdefault(t, []).append((i, c))

    def top_k(self, query: str, k: int = 2) -> list[int]:
        q = _WORD.findall(query.lower())
        scores = {}
        for t in set(q):
            if t not in self.postings:
                continue
            idf = self.idf[t]
            for i, c in self.postings[t]:
                dl = self.lens[i]
                s = idf * (c * (self.k1 + 1)) / (c + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                scores[i] = scores.get(i, 0.0) + s
        return [i for i, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--mode", default="core", choices=["core", "tool", "tool_lora"])
    ap.add_argument("--lora", default="gsm8k")
    ap.add_argument("--label", default="retrieval")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    tr = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "train.parquet")).read().to_pydict()
    te = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "test.parquet")).read().to_pydict()
    train_q = [" ".join(str(q).split()) for q in tr["question"]]
    train_sol = [clean_solution(a) for a in tr["answer"]]
    bm25 = BM25(train_q)
    disp = Dispatcher(tokenizer=tok, device=args.device, tot_samples=0)
    if args.mode == "tool_lora":
        model = disp._get("tool")
        model.set_lora(args.lora)
    rng = random.Random(args.seed)
    idx = list(range(len(te["question"])))
    rng.shuffle(idx)
    rows = []
    ok = 0
    for rank, i in enumerate(idx[: args.n]):
        q = " ".join(str(te["question"][i]).split())
        gold = gold_gsm8k(te["answer"][i])
        ex_ids = bm25.top_k(q, args.k) if args.k > 0 else []
        parts = []
        if ex_ids:
            parts.append("Solve the math word problems. Show the steps and end with #### <answer>.")
            for j in ex_ids:
                parts.append(f"Question: {train_q[j]}\nSolution: {train_sol[j]}")
        parts.append(f"Question: {q}\nSolution:")
        instr = "\n\n".join(parts)
        if args.mode == "core":
            r = disp.answer(instr, max_new_tokens=args.max_new, decision=RouteDecision("core", None, "direct", "fewshot"))
            pred = str(r.get("answer", ""))
        else:
            cfg = AgentConfig(max_new_tokens=args.max_new, use_tools=True, guided=True, temperature=0.0, seed=900 + rank)
            out = Agent(model if args.mode == "tool_lora" else disp._get("tool"), tok, cfg).run(instr)
            pred = str(out.get("answer", ""))
        good = numeric_match(pred, gold) or exact_match(pred, gold)
        ok += int(good)
        rows.append({"i": i, "ok": good, "gold": gold, "pred": pred[:60], "exemplars": ex_ids})
        print(f"[{args.label}] {rank + 1}/{args.n} {'OK' if good else 'FAIL'} gold={gold} pred={pred[:40]!r}", flush=True)
    print(f"[{args.label}] GSM8K few-shot(k={args.k}, {args.mode}) {ok}/{args.n} = {ok / args.n:.1%}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "mode": args.mode, "k": args.k, "ok": ok,
                                              "n": args.n, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
