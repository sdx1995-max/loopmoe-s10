"""Run selective GRPO on the s10 20-expert model (8 GB VRAM budget).

Example::

    python scripts/run_grpo.py --init checkpoints\\s10_st3_e17\\latest.pt \\
        --tag s10_grpo --steps 60 --prompts-per-batch 4 --group-size 8 \\
        --max-new 768 --temperature 0.8 --kl-beta 0.02 --lr 1e-5 \\
        --ckpt-every 10

Only the routed experts ``--experts`` (default 0,1,2 = E10,E3,E17) and the two
block routers are trainable; the rest of the policy is frozen and a frozen
reference copy of the policy is used for the per-token KL penalty.  Prompts are
sampled from the verifiable mix (40% logic_truth, 35% logic_knights,
25% code_output; medium/hard), G completions per prompt, binary exact-answer
reward (structured verifier for logic_knights; truncated completions score 0).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.grpo import (  # noqa: E402
    DEFAULT_MIX,
    MIX_PRESETS,
    GRPOConfig,
    configure_trainable,
    grpo_train,
)
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def parse_ints(text: str):
    return tuple(int(x) for x in str(text).split(",") if x.strip())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "s10_st3_e17" / "latest.pt"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "s10_grpo"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports_s10"))
    ap.add_argument("--tag", default="s10_grpo")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--prompt-max-tokens", type=int, default=220)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--aux-coef", type=float, default=0.002)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--prompts-per-batch", type=int, default=4)
    ap.add_argument("--max-skip-attempts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=9701)
    ap.add_argument("--experts", default="0,1,2")
    ap.add_argument("--no-routers", action="store_true")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--routing-every", type=int, default=1)
    ap.add_argument("--log-name", default=None)
    ap.add_argument("--mix-preset", choices=sorted(MIX_PRESETS), default="default")
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    log_name = args.log_name or f"grpo_{args.tag}.jsonl"

    tokenizer = BPETokenizer.load(args.tokenizer)
    t0 = time.time()
    policy, state = load_model(args.init, device="cpu", use_ema=True)
    cfg = GRPOConfig(
        group_size=args.group_size, temperature=args.temperature, top_p=args.top_p,
        top_k=args.top_k, max_new_tokens=args.max_new, prompt_max_tokens=args.prompt_max_tokens,
        kl_beta=args.kl_beta, aux_coef=args.aux_coef, lr=args.lr,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        prompts_per_batch=args.prompts_per_batch, max_skip_attempts=args.max_skip_attempts,
        seed=args.seed, grad_checkpoint=not args.no_grad_checkpoint,
        expert_indices=parse_ints(args.experts), routers=not args.no_routers,
        ckpt_every=args.ckpt_every, routing_every=args.routing_every,
        mix=MIX_PRESETS[args.mix_preset],
    )
    sel = configure_trainable(policy, cfg.expert_indices, cfg.routers)
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    print(
        f"[grpo] init {args.init} (kind={state.get('kind')} step={state.get('step')}) "
        f"trainable={sel['trainable_params'] / 1e6:.2f}M / total={sel['total_params'] / 1e6:.2f}M "
        f"(experts={cfg.expert_indices}, routers={cfg.routers})",
        flush=True,
    )
    print(
        f"[grpo] cfg: steps={args.steps} G={cfg.group_size} prompts/batch={cfg.prompts_per_batch} "
        f"temp={cfg.temperature} max_new={cfg.max_new_tokens} kl_beta={cfg.kl_beta} "
        f"aux_coef={cfg.aux_coef} lr={cfg.lr} grad_ckpt={cfg.grad_checkpoint} mix={args.mix_preset}",
        flush=True,
    )
    summary = grpo_train(
        policy, ref, tokenizer, cfg, steps=args.steps,
        ckpt_dir=args.ckpt_dir, reports_dir=args.reports_dir,
        device=args.device, log_name=log_name, tag=args.tag,
    )
    summary["init"] = args.init
    summary["init_state"] = {"kind": state.get("kind"), "step": state.get("step")}
    out = Path(args.reports_dir) / f"grpo_{args.tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[grpo] done: {summary['elapsed_s']}s total, wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
