"""Pretrain LoopMoE on the tokenized 500M-token mixture.

Examples::

    python scripts/train_pretrain.py                    # full main_run (resumes latest.pt if present)
    python scripts/train_pretrain.py --resume none      # fresh start
    python scripts/train_pretrain.py --max-steps 30    # short smoke run
    python scripts/train_pretrain.py --config small_fallback --total-tokens 500000000

Checkpoints go to ``checkpoints/pretrain/`` (``latest.pt`` plus the last few
step archives) and JSONL histories to ``reports/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.adaptive import AdaptiveCurriculum, AdaptiveMixture  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.data import PretrainData, load_manifest  # noqa: E402
from loopmoe.expand import expanded_model_from_state  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.plan import INITIAL_DOMAIN_WEIGHTS, PRETRAIN_DOMAINS  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.trainer import (  # noqa: E402
    TrainConfig,
    Trainer,
    effective_micro_batch,
    parse_seq_schedule,
    planned_total_steps,
)

MODEL_PRESETS = {
    "main_run": ModelConfig.main_run,
    "small_fallback": ModelConfig.small_fallback,
    "main_run_e20": ModelConfig.main_run_e20,
    "main_run_e20_wide": ModelConfig.main_run_e20_wide,
    "main_run_e10_base": ModelConfig.main_run_e10_base,
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "shards" / "pretrain" / "manifest.json"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "pretrain"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--config", choices=sorted(MODEL_PRESETS), default="main_run")
    ap.add_argument("--total-tokens", type=int, default=500_000_000)
    ap.add_argument("--resume", default="auto", help="'auto', 'none', or a checkpoint path")
    ap.add_argument("--init-from", default=None,
                    help="warm-start model weights from this checkpoint (fresh optimizer/EMA, step 0)")
    ap.add_argument("--init-ckpt", default=None,
                    help="warm-start from any checkpoint using ITS model_config and weights "
                         "(fresh optimizer/EMA, step 0; --config is ignored)")
    ap.add_argument("--expand-from", default=None,
                    help="warm-start by expanding this checkpoint's model to the --config architecture")
    ap.add_argument("--donors", default="6,1,14,12",
                    help="comma list of routed-expert indices cloned for new experts (--expand-from)")
    ap.add_argument("--expert-noise", type=float, default=0.002)
    ap.add_argument("--router-noise", type=float, default=0.01)
    ap.add_argument("--seq-schedule", default=None,
                    help="sequence schedule, e.g. '1024' or '0.0:256,0.5:512,0.75:1024'")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-at-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--keep-ckpts", type=int, default=3)
    ap.add_argument("--mixture-update-tokens", type=int, default=8_000_000)
    ap.add_argument("--probe-every-tokens", type=int, default=5_000_000)
    ap.add_argument("--probe-domains", type=int, default=1, help="domains probed per probe event (rotates)")
    ap.add_argument("--probe-tasks", type=int, default=24)
    ap.add_argument("--probe-max-new", type=int, default=256)
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--no-mixture", action="store_true")
    ap.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="enable gradient checkpointing (slower, lower VRAM; off by default since sequence-adaptive "
        "micro-batching already keeps peak memory low on 8GB)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    if not manifest.get("complete", True):
        missing = manifest.get("missing_streams", [])
        print(f"[pretrain] WARNING manifest incomplete, missing {len(missing)} stream(s): {missing[:5]}", flush=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    data = PretrainData(args.manifest, domain_weights=dict(INITIAL_DOMAIN_WEIGHTS))
    print(
        f"[pretrain] data: {len(data.streams)} streams, {data.total_tokens() / 1e6:.2f}M tokens in manifest; "
        f"domains={list(data.domains)}",
        flush=True,
    )

    init_ckpt_state = None
    if args.init_ckpt:
        init_ckpt_path = Path(args.init_ckpt)
        if not init_ckpt_path.exists():
            raise SystemExit(f"init checkpoint not found: {init_ckpt_path}")
        init_ckpt_state = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        model_cfg = ModelConfig.from_dict(init_ckpt_state["model_config"])
    else:
        resume_cfg_path = None
        if args.resume and str(args.resume).lower() != "none":
            resume_cfg_path = (Path(args.ckpt_dir) / "latest.pt") if str(args.resume).lower() == "auto" else Path(args.resume)
        if resume_cfg_path is not None and resume_cfg_path.exists():
            _resume_state = torch.load(resume_cfg_path, map_location="cpu", weights_only=False)
            model_cfg = ModelConfig.from_dict(_resume_state["model_config"])
            print(f"[pretrain] resume config from {resume_cfg_path}", flush=True)
        else:
            model_cfg = MODEL_PRESETS[args.config]()
    if model_cfg.vocab_size != tokenizer.total_vocab_size:
        raise SystemExit(
            f"model vocab {model_cfg.vocab_size} != tokenizer total vocab {tokenizer.total_vocab_size}"
        )
    torch.manual_seed(args.seed)
    warm_start = None
    if args.expand_from:
        src = Path(args.expand_from)
        if not src.exists():
            raise SystemExit(f"expand source checkpoint not found: {src}")
        src_state = torch.load(src, map_location="cpu", weights_only=False)
        donors = [int(x) for x in str(args.donors).split(",") if x.strip()]
        model = expanded_model_from_state(
            src_state,
            model_cfg,
            donors=donors,
            expert_noise=args.expert_noise,
            router_noise=args.router_noise,
            seed=args.seed,
        )
        warm_start = (
            f"expanded {src} -> {args.config} "
            f"(donors={donors}, expert_noise={args.expert_noise}, router_noise={args.router_noise})"
        )
    elif args.init_from:
        src = Path(args.init_from)
        if not src.exists():
            raise SystemExit(f"init checkpoint not found: {src}")
        src_state = torch.load(src, map_location="cpu", weights_only=False)
        model = LoopMoE(model_cfg)
        model.load_state_dict(src_state["model"])
        warm_start = f"warm-started weights from {src}"
    elif init_ckpt_state is not None:
        model = LoopMoE(model_cfg)
        model.load_state_dict(init_ckpt_state["model"])
        warm_start = f"warm-started from {args.init_ckpt} (config from checkpoint)"
    else:
        model = LoopMoE(model_cfg)
    model.gradient_checkpointing = bool(args.grad_checkpoint)
    if warm_start:
        print(f"[pretrain] warm start: {warm_start}; fresh optimizer/EMA, step 0", flush=True)
    breakdown = model.param_breakdown()
    print(
        f"[pretrain] model {args.config}: {breakdown['total'] / 1e6:.2f}M total params, "
        f"~{breakdown['active_approx'] / 1e6:.2f}M active/embedding-inclusive "
        f"(d={model_cfg.d_model}, blocks={model_cfg.n_layers_per_loop}x{model_cfg.n_loops} loops, "
        f"experts={model_cfg.n_experts} top{model_cfg.top_k} + {model_cfg.n_shared} shared, "
        f"d_ff={model_cfg.d_ff})",
        flush=True,
    )

    mixture = None
    if not args.no_mixture and args.mixture_update_tokens > 0:
        mixture = AdaptiveMixture(
            domains=list(PRETRAIN_DOMAINS), initial_weights=dict(INITIAL_DOMAIN_WEIGHTS)
        )
    curriculum = None
    if not args.no_curriculum and args.probe_every_tokens > 0:
        curriculum = AdaptiveCurriculum(domains=list(PRETRAIN_DOMAINS))

    seq_schedule = (
        parse_seq_schedule(args.seq_schedule) if args.seq_schedule else TrainConfig.seq_schedule
    )
    cfg = TrainConfig(
        total_tokens=args.total_tokens,
        seq_schedule=seq_schedule,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        ema_decay=args.ema_decay,
        log_every_steps=args.log_every,
        ckpt_every_steps=args.ckpt_every,
        keep_checkpoints=args.keep_ckpts,
        mixture_update_tokens=args.mixture_update_tokens if mixture is not None else 0,
        probe_every_tokens=args.probe_every_tokens if curriculum is not None else 0,
        probe_domains_per_probe=args.probe_domains,
        probe_tasks_per_bucket=args.probe_tasks,
        probe_max_new_tokens=args.probe_max_new,
        seed=args.seed,
        use_autocast=(device.type == "cuda"),
    )
    total_steps = planned_total_steps(cfg.total_tokens, cfg.micro_batch, cfg.grad_accum, cfg.seq_schedule)
    base_seq = min(int(s) for _, s in cfg.seq_schedule)
    print(
        f"[pretrain] total_tokens={cfg.total_tokens / 1e6:.1f}M planned_steps={total_steps} "
        f"micro_batch={cfg.micro_batch} (at seq {base_seq}; "
        f"-> {effective_micro_batch(cfg.micro_batch, 512, base_seq) if cfg.total_tokens else cfg.micro_batch} at 512) "
        f"grad_accum={cfg.grad_accum} lr={cfg.lr} grad_ckpt={model.gradient_checkpointing} device={device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        flush=True,
    )

    trainer = Trainer(
        model,
        data,
        cfg,
        tokenizer=tokenizer,
        curriculum=curriculum,
        mixture=mixture,
        device=str(device),
        ckpt_dir=args.ckpt_dir,
        reports_dir=args.reports_dir,
    )
    if warm_start is not None:
        pass  # fresh optimizer / EMA / step counters; do not resume old state
    elif args.resume and str(args.resume).lower() != "none":
        t0 = time.time()
        resumed = trainer.try_resume(args.resume)
        if resumed:
            print(
                f"[pretrain] resumed from checkpoint: step {trainer.step}, "
                f"tokens {trainer.tokens_seen / 1e6:.2f}M, elapsed {trainer.elapsed_seconds / 60:.1f}m "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
        else:
            print("[pretrain] no checkpoint found; starting fresh", flush=True)
    trainer.train(max_steps=args.max_steps, stop_at_tokens=args.stop_at_tokens)


if __name__ == "__main__":
    main()
