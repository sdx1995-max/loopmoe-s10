"""Passkey retrieval in long context (2k / 4k / 8k, depths 10/50/90%).

Builds a prompt from a long filler document (tokenized Gutenberg text) with a
passkey sentence inserted at a given depth, then asks the model to recall the
number.  Used to verify the long-context fine-tuned checkpoint behaves well at
7-8k positions, not just lower NLL.

Usage: python scripts/longctx_passkey.py --checkpoint checkpoints/s10_long8k/latest.pt \
    --lengths 2048 4096 8192 --depths 0.1 0.5 0.9 --trials 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from loopmoe.checkpoint import read_checkpoint  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.longctx import load_val_docs  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "s10_long8k" / "latest.pt"))
    ap.add_argument("--val", default=str(ROOT / "data" / "longctx" / "val.jsonl"))
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "longctx_passkey.json"))
    args = ap.parse_args()

    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    state = read_checkpoint(args.checkpoint, map_location="cpu")
    cfg = ModelConfig.from_dict(state["model_config"])
    model = LoopMoE(cfg)
    model.load_state_dict(state["model"])
    if state.get("ema"):
        from loopmoe.checkpoint import apply_ema_shadow
        apply_ema_shadow(model, state["ema"])
    model.cuda().eval()
    model.gradient_checkpointing = False
    eos = int(getattr(tok, "eos_id", 8191))
    pad = int(getattr(tok, "pad_id", 8189))
    seq_cap = int(cfg.max_seq_len)
    docs = load_val_docs(args.val, n=12)
    results = []
    for T in args.lengths:
        if T + 48 > seq_cap:
            print(f"skip T={T} > max_seq_len {seq_cap}")
            continue
        for depth in args.depths:
            ok = 0
            tot = 0
            for trial in range(args.trials):
                filler = docs[(trial + int(depth * 10)) % len(docs)]
                key = str(100000 + (trial * 7919 + int(depth * 100) + T) % 899999)
                sentence = f" The secret passkey is {key}. Remember this passkey. "
                n_ctx = T - 40
                n_prefix = int(n_ctx * depth)
                # keep sentence inside the context
                n_prefix = max(0, min(n_prefix, max(0, n_ctx - 20)))
                ids_a = filler[:n_prefix]
                ids_b = filler[n_prefix:n_ctx]
                text_a = tok.decode(ids_a)
                text_b = tok.decode(ids_b)
                question = "\n\nWhat is the secret passkey? Answer with the number only.\n\n### Response:\n"
                text = "### Instruction:\nRead the text and answer the question.\n\n" + text_a + sentence + text_b + question
                ids = tok.encode(text)
                if len(ids) > seq_cap - args.max_new:
                    ids = ids[: seq_cap - args.max_new]
                x = torch.tensor([ids], dtype=torch.long, device="cuda")
                mask = torch.ones_like(x, dtype=torch.bool)
                gen = torch.Generator(device="cuda"); gen.manual_seed(1234 + trial)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out_ids, out_mask = model.generate_batch(
                        x, attention_mask=mask, max_new_tokens=args.max_new, eos_id=eos, pad_id=pad,
                        temperature=0.0, generator=gen,
                    )
                row = out_ids[0].tolist()
                gen_out = []
                for tid, valid in zip(row, out_mask[0].tolist()):
                    if not valid:
                        break
                    if tid == eos:
                        break
                    gen_out.append(tid)
                ans = tok.decode(gen_out)
                good = key in ans
                ok += int(good); tot += 1
                if trial == 0:
                    print(f"T={T} depth={depth:.1f} prompt_tokens={x.shape[1]} key={key} -> {ans[:60]!r} {'OK' if good else 'MISS'}", flush=True)
            results.append({"T": T, "depth": depth, "ok": ok, "n": tot})
            print(f"  [T={T} depth={depth:.1f}] {ok}/{tot}", flush=True)
    Path(args.out).write_text(json.dumps({"checkpoint": args.checkpoint, "results": results}, indent=1))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
