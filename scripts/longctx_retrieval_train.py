"""Selective retrieval training for long context (passkey / multi-needle / long-RAG).

Trains ONLY the attention projections (qkv = W_q/W_k/W_v and o_proj = W_o) of
an existing checkpoint (experts, router, embeddings and norms stay frozen) on
synthetic retrieval examples 2k-8k tokens long, with loss on the answer tokens.

Example prompt format (matches scripts/longctx_passkey.py):
    ### Instruction:
    Read the text and answer the question.

    <filler text with the needle(s) inserted at random depth>

    <question>
    ### Response:
    #### <number>

Usage:
  python scripts/longctx_retrieval_train.py --init checkpoints/s10_ntk_tools/latest.pt \
     --out-dir checkpoints/s10_ntk_tools_passkey --steps 400 --grad-accum 2 --lr 1e-4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from loopmoe.longctx import load_for_long  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

COLORS = ["red", "blue", "green", "gold", "silver", "black", "white", "purple", "orange", "yellow"]
ENTITIES = ["Valoria", "Kestrel", "Marrow", "Tindal", "Ostrava", "Bramwell", "Caldris", "Lorne", "Fennwick", "Ashby", "Dunmore", "Gale"]
ATTRS = ["population", "height", "area", "score", "length", "capacity"]
INSTR_PREFIX = "### Instruction:\nRead the text and answer the question.\n\n"


def lr_at(step: int, total: int, base: float, warmup: int, min_ratio: float) -> float:
    if warmup > 0 and step <= warmup:
        return base * step / warmup
    prog = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def make_example(rng: random.Random, tok, buf: np.ndarray, seq_len: int, kind: str | None = None):
    kind = kind or rng.choices(["single", "multi", "rag"], weights=[0.40, 0.35, 0.25])[0]
    if kind == "single":
        key = str(rng.randint(10000, 999999))
        facts = [(f" The secret passkey is {key}. Remember this passkey. ", key)]
        question = "What is the secret passkey? Answer with the number only."
        answer = key
    elif kind == "multi":
        nf = rng.randint(2, 4)
        colors = rng.sample(COLORS, nf)
        facts = []
        keys = {}
        for c in colors:
            k = str(rng.randint(10000, 999999))
            keys[c] = k
            facts.append((f" The passkey for the {c} door is {k}.", k))
        tc = rng.choice(colors)
        answer = keys[tc]
        question = f"What is the passkey for the {tc} door? Answer with the number only."
    else:
        ent = rng.choice(ENTITIES)
        attr = rng.choice(ATTRS)
        val = str(rng.randint(1000, 999999))
        facts = [(f" According to the reference, the {attr} of {ent} is {val}.", val)]
        question = f"What is the {attr} of {ent}? Answer with the number only."
        answer = val
    target_len = seq_len  # fixed length avoids allocator churn on 8 GB VRAM
    prefix = tok.encode(INSTR_PREFIX)
    suffix = tok.encode("\n\n" + question + "\n\n### Response:\n")
    resp = tok.encode(f"#### {answer}")
    eos = int(getattr(tok, "eos_id", 8191))
    fact_ids = [tok.encode(f[0]) for f in facts]
    overhead = len(prefix) + len(suffix) + len(resp) + 1 + sum(len(f) for f in fact_ids)
    budget = max(256, target_len - overhead)
    if budget + overhead > seq_len:
        budget = seq_len - overhead
    start = int(rng.randint(0, len(buf) - budget - 1))
    filler = np.asarray(buf[start:start + budget], dtype=np.int64)
    # insert facts at sorted random depths
    fracs = sorted(rng.uniform(0.05, 0.95) for _ in facts)
    pos = [int(f * budget) for f in fracs]
    pieces = []
    prev = 0
    for p, fids in zip(pos, fact_ids):
        pieces.append(filler[prev:p])
        pieces.append(np.asarray(fids, dtype=np.int64))
        prev = p
    pieces.append(filler[prev:])
    ctx = np.concatenate(pieces)
    prompt = np.concatenate([np.asarray(prefix, dtype=np.int64), ctx, np.asarray(suffix, dtype=np.int64)])
    full = np.concatenate([prompt, np.asarray(resp, dtype=np.int64), np.asarray([eos], dtype=np.int64)])
    if len(full) > seq_len:
        full = full[:seq_len]
    x = torch.from_numpy(full[:-1].copy()).unsqueeze(0)
    y = torch.from_numpy(full[1:].copy()).unsqueeze(0)
    plen = min(len(prompt), len(full) - 1)
    y[:, : max(0, plen - 1)] = -100
    return x, y


def make_replay_example(rng: random.Random, tok, examples: list):
    ex = examples[rng.randrange(len(examples))]
    instr = str(ex.get("instruction", "")).strip()
    resp = str(ex.get("response", "")).strip()
    prompt = f"### Instruction:\n{instr}\n\n### Response:\n"
    p = tok.encode(prompt)
    r = tok.encode(resp) + [int(getattr(tok, "eos_id", 8191))]
    full = p + r
    if len(full) > 1024:
        full = full[:1024]
    x = torch.tensor(full[:-1], dtype=torch.long).unsqueeze(0)
    y = torch.tensor(full[1:], dtype=torch.long).unsqueeze(0)
    y[:, : max(0, len(p) - 1)] = -100
    return x, y


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "s10_ntk_tools" / "latest.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "longctx" / "train.bin"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints" / "s10_ntk_tools_passkey"))
    ap.add_argument("--tag", default="passkey")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--replay-frac", type=float, default=0.15)
    ap.add_argument("--replay-data", default=str(ROOT / "data" / "sft" / "train.jsonl"))
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--adapter-rank", type=int, default=0,
                    help=">0: add a low-rank attention adapter active ONLY when T>orig_len and train only it")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.num_threads))
    rng = random.Random(args.seed)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    buf = np.memmap(args.data, dtype=np.uint16, mode="r")
    replay_examples = []
    if args.replay_frac > 0:
        for line in Path(args.replay_data).read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                ex = json.loads(line)
            except Exception:
                continue
            if ex.get("prompt_kind", "plain") == "plain":
                replay_examples.append(ex)
        rng.shuffle(replay_examples)
        replay_examples = replay_examples[:3000]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    if args.adapter_rank and args.adapter_rank > 0:
        from loopmoe.checkpoint import apply_ema_shadow, read_checkpoint
        from loopmoe.config import ModelConfig
        from loopmoe.model import LoopMoE
        st = read_checkpoint(args.init, map_location="cpu")
        cfg = ModelConfig.from_dict(st["model_config"])
        cfg.long_adapter_rank = int(args.adapter_rank)
        model = LoopMoE(cfg)
        missing, unexpected = model.load_state_dict(st["model"], strict=False)
        if unexpected or any("la_" not in k for k in missing):
            raise SystemExit(f"adapter load mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
        if st.get("ema"):
            apply_ema_shadow(model, st["ema"])
        model.to(args.device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        params = []
        names = []
        for n, p in model.named_parameters():
            if "la_" in n:
                p.requires_grad_(True)
                params.append(p)
                names.append(n)
    else:
        model, state = load_for_long(args.init, None, device=args.device, use_ema=True)
        cfg = model.cfg
        for p in model.parameters():
            p.requires_grad_(False)
        params = []
        names = []
        for n, p in model.named_parameters():
            if n.endswith(".attn.qkv.weight") or n.endswith(".attn.o_proj.weight"):
                p.requires_grad_(True)
                params.append(p)
                names.append(n)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
    model.train()
    model.gradient_checkpointing = True
    total_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in params)
    print(f"[retr] init={args.init} trainable={n_train:,}/{total_params:,} tensors={len(names)} ({names}) "
          f"steps={args.steps} accum={args.grad_accum} lr={args.lr} replay={args.replay_frac}", flush=True)
    lf = log_path.open("a", encoding="utf-8")
    t0 = time.time()
    tok_seen = 0

    def save_ckpt(step: int):
        rec = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "model_config": cfg.to_dict(), "ema": None, "step": step, "kind": f"retrieval_{args.tag}"}
        tmp = out_dir / f"step_{step:04d}.pt.tmp"
        torch.save(rec, tmp)
        tmp.replace(out_dir / f"step_{step:04d}.pt")
        torch.save(rec, out_dir / "latest.pt")

    for step in range(1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats() if args.device.startswith("cuda") else None
        lr = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ce_sum = 0.0
        for _micro in range(args.grad_accum):
            if replay_examples and rng.random() < args.replay_frac:
                x, y = make_replay_example(rng, tok, replay_examples)
            else:
                x, y = make_example(rng, tok, buf, args.seq_len)
            x = x.to(args.device); y = y.to(args.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                _logits, ce, _aux, _z = model(x, labels=y)
            if not ce.requires_grad:
                # adapter mode: short replay examples do not touch the adapter
                del x, y, ce, _logits
                continue
            (ce / args.grad_accum).backward()
            ce_sum += float(ce.detach())
            tok_seen += int(x.shape[1])
            del x, y, ce, _logits
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        if args.device.startswith("cuda") and torch.cuda.memory_reserved() > (7400 << 20):
            torch.cuda.empty_cache()
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {"step": step, "ce": round(ce_sum / args.grad_accum, 4), "lr": lr, "grad_norm": round(float(gn), 4),
                   "tokens": tok_seen, "elapsed_s": round(time.time() - t0, 1),
                   "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20, 0) if args.device.startswith("cuda") else 0}
            print(f"[retr] step {step}/{args.steps} ce={rec['ce']:.4f} gn={rec['grad_norm']:.3f} lr={lr:.2e} "
                  f"tok/s={tok_seen / max(1e-3, rec['elapsed_s']):.0f} elapsed={rec['elapsed_s']:.0f}s vram={rec['peak_reserved_mib']:.0f}MiB", flush=True)
            lf.write(json.dumps(rec) + "\n"); lf.flush()
        if args.ckpt_every and (step % args.ckpt_every == 0 or step == args.steps):
            save_ckpt(step)
            print(f"[retr] saved step_{step:04d}.pt", flush=True)
    lf.close()
    print(f"[retr] done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
