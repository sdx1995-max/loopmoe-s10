"""Train the from-scratch byte-level BPE tokenizer on a balanced multi-domain sample.

Regular vocab default is 8189 so that with 3 special tokens
(<|pad|>, <|bos|>, <|eos|>) the total embedding vocab is exactly 8192.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.sources import iter_source, iter_with_char_budget  # noqa: E402
from loopmoe.synthetic import registry  # noqa: E402
from loopmoe.tokenizer import BPETokenizer, DEFAULT_SPECIAL_TOKENS  # noqa: E402

# Relative character shares (sum = 100).
PLAN = [
    ("tinystories", 20.0),
    ("simplestories", 10.0),
    ("cosmopedia", 8.0),
    ("fineweb-edu", 8.0),
    ("finemath", 5.0),
    ("krynex-math-logic", 6.0),
    ("krynex-digital-logic", 8.0),
    ("gsm8k-train", 1.5),
    ("orca-math", 1.5),
    ("stack-smol-c", 4.0),
    ("stack-smol-cpp", 5.0),
    ("ajibawa-c", 4.0),
    ("ajibawa-cpp", 5.0),
    ("smoltalk-openhermes", 2.5),
    ("smoltalk-numina", 2.5),
    ("smoltalk-metamathqa", 1.0),
    ("smoltalk-selfoss", 1.0),
    ("smoltalk-everyday", 0.5),
    ("synthetic", 7.0),
]

SYNTHETIC_MIX = {"math": 40, "logic": 30, "code": 15, "story": 5, "instruct": 10}


def synthetic_texts(budget_chars: int, seed: int = 0) -> Iterator[str]:
    used = 0
    for ex in registry.iter_examples(SYNTHETIC_MIX, count=10**9, seed=seed):
        text = registry.format_sft(ex) + "\n\n"
        if used >= budget_chars:
            return
        if used + len(text) > budget_chars:
            text = text[: budget_chars - used]
        used += len(text)
        yield text


def build_text_stream(max_chars: int, seed: int = 0) -> Iterator[str]:
    total_weight = sum(w for _, w in PLAN)
    for name, weight in PLAN:
        budget = int(max_chars * weight / total_weight)
        if budget <= 0:
            continue
        t0 = time.time()
        if name == "synthetic":
            it = synthetic_texts(budget, seed=seed)
        else:
            it = iter_with_char_budget(iter_source(name), budget)
        got = 0
        for text in it:
            got += len(text)
            yield text
        print(f"[tok] {name:22s} {got / 1e6:6.2f}M chars in {time.time() - t0:5.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--vocab-size", type=int, default=8189, help="regular BPE vocab (excluding specials)")
    ap.add_argument("--max-chars", type=int, default=20_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pair-count", type=int, default=2)
    args = ap.parse_args()

    print(f"[tok] training BPE vocab={args.vocab_size} (+{len(DEFAULT_SPECIAL_TOKENS)} specials) "
          f"on {args.max_chars / 1e6:.1f}M chars", flush=True)
    t0 = time.time()
    tok = BPETokenizer.train(
        build_text_stream(args.max_chars, seed=args.seed),
        vocab_size=args.vocab_size,
        special_tokens=DEFAULT_SPECIAL_TOKENS,
        max_chars=args.max_chars + 100_000,  # budgets may overshoot by <1 text
        min_pair_count=args.min_pair_count,
        verbose=True,
    )
    elapsed = time.time() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out)

    # Quick encode benchmark / round-trip check on held-out style text.
    sample = (
        "Once upon a time, a little fox sat beside the river and counted 47 red apples. "
        "Then she added 38 more, so she had 47 + 38 = 85 apples.\n"
        "int sum(int *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }\n"
        "All Zargs are Blints. All Blints are Crems. Is every Zarg a Crem? Answer: Yes.\n"
    )
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
    t1 = time.time()
    for _ in range(200):
        tok.encode(sample)
    enc_speed = len(sample) * 200 / max(1e-9, time.time() - t1)
    info = {
        "vocab_size": tok.vocab_size,
        "total_vocab_size": tok.total_vocab_size,
        "merges": len(tok.merges),
        "train_seconds": round(elapsed, 2),
        "max_chars": args.max_chars,
        "sample_chars_per_token": round(len(sample) / max(1, len(ids)), 3),
        "encode_chars_per_sec_cached_sample": int(enc_speed),
    }
    (out.parent / "tokenizer_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("[tok] saved", out, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
