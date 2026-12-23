"""Training loop for LoopMoE pretraining.

Features
--------
* Sequence-length curriculum driven by token progress (256 -> 512 -> 1024).
* WSD learning-rate schedule with planned total optimizer steps.
* bf16 autocast forward/backward on CUDA (fp32 master weights + AdamW).
* Gradient accumulation, gradient clipping and an EMA shadow model.
* Online ``AdaptiveMixture`` domain weights and ``AdaptiveCurriculum``
  difficulty-bucket probes, logged to JSONL histories.
* Resumable checkpoints (``latest.pt`` + rotated archives ``ckpt_<step>.pt``).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .adaptive import (
    AdaptiveCurriculum,
    AdaptiveMixture,
    build_probe_bank,
    probe_domain,
)
from .optim import ModelEMA, build_optimizer, set_optimizer_lr, wsd_lr_multiplier


# ------------------------------------------------------------------ schedules
def effective_micro_batch(micro_batch: int, seq_len: int, base_seq_len: int) -> int:
    """Shrink the micro-batch as the sequence curriculum grows.

    ``micro_batch`` is defined at the first sequence length of the schedule
    (``base_seq_len``); beyond it the batch shrinks so each micro-batch keeps
    roughly the same token count (and activation memory) at every sequence
    length, never dropping below one sequence.
    """
    base = max(1, int(base_seq_len))
    seq = max(1, int(seq_len))
    return max(1, (int(micro_batch) * base) // seq)


def planned_total_steps(
    total_tokens: int,
    micro_batch: int,
    grad_accum: int,
    seq_schedule: Sequence[Tuple[float, int]],
) -> int:
    """Expected optimizer steps over ``total_tokens`` under the seq schedule.

    Accounts for sequence-adaptive micro-batching (see
    :func:`effective_micro_batch`): every micro-batch processes about the same
    number of tokens regardless of sequence length.
    """
    schedule = sorted((float(t), int(s)) for t, s in seq_schedule)
    if not schedule:
        return 1
    base_seq = max(1, schedule[0][1])
    steps = 0.0
    for i, (start, seq_len) in enumerate(schedule):
        if start >= 1.0:
            break
        end = schedule[i + 1][0] if i + 1 < len(schedule) else 1.0
        end = min(1.0, end)
        seg_tokens = max(0.0, total_tokens * (end - start))
        eff = effective_micro_batch(micro_batch, seq_len, base_seq)
        steps += seg_tokens / max(1, eff * grad_accum * seq_len)
    return max(1, int(round(steps)))


def seq_len_for_progress(progress: float, seq_schedule: Sequence[Tuple[float, int]]) -> int:
    seq = int(seq_schedule[0][1])
    for thr, s in sorted((float(t), int(s)) for t, s in seq_schedule):
        if progress + 1e-12 >= thr:
            seq = int(s)
    return seq


def parse_seq_schedule(spec: str) -> Tuple[Tuple[float, int], ...]:
    """Parse a CLI sequence-schedule string into ``((progress, seq_len), ...)``.

    Examples: ``"1024"`` -> ``((0.0, 1024),)`` (constant 1024 everywhere);
    the default curriculum is ``"0.0:256,0.5:512,0.75:1024"``.
    """
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("empty sequence schedule")
    out: List[Tuple[float, int]] = []
    for part in parts:
        if ":" in part:
            thr, seq = part.split(":", 1)
            out.append((float(thr), int(seq)))
        else:
            out.append((0.0, int(part)))
    out.sort(key=lambda x: x[0])
    if out[0][0] > 0.0:
        raise ValueError(f"sequence schedule must start at progress 0.0, got {out[0][0]}")
    for _, seq in out:
        if seq < 2:
            raise ValueError(f"sequence length must be >= 2, got {seq}")
    return tuple(out)


# --------------------------------------------------------------------- config
@dataclass
class TrainConfig:
    total_tokens: int = 500_000_000
    seq_schedule: Tuple[Tuple[float, int], ...] = ((0.0, 256), (0.5, 512), (0.75, 1024))
    # ``micro_batch`` is the batch size at the first sequence length; it shrinks
    # automatically at longer sequences to hold activation memory constant.
    micro_batch: int = 16
    grad_accum: int = 2
    lr: float = 1.5e-3
    min_lr_frac: float = 0.10
    warmup_frac: float = 0.02
    stable_frac: float = 0.80
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    log_every_steps: int = 10
    ckpt_every_steps: int = 1000
    keep_checkpoints: int = 3
    domain_loss_every_steps: int = 5
    mixture_update_tokens: int = 8_000_000
    probe_every_tokens: int = 0          # 0 disables probing (no curriculum updates)
    probe_domains_per_probe: int = 1     # rotate this many domains per probe
    probe_tasks_per_bucket: int = 24
    probe_max_new_tokens: int = 256
    probe_max_prompt_tokens: int = 180
    probe_batch_size: int = 24
    probe_seed: int = 20261026
    seed: int = 1337
    use_autocast: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seq_schedule"] = [list(x) for x in self.seq_schedule]
        d["betas"] = list(self.betas)
        return d


# -------------------------------------------------------------------- trainer
class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        data,
        cfg: TrainConfig,
        out_dir: Optional[str | Path] = None,
        tokenizer=None,
        curriculum: Optional[AdaptiveCurriculum] = None,
        mixture: Optional[AdaptiveMixture] = None,
        device: Optional[str] = None,
        ckpt_dir: Optional[str | Path] = None,
        reports_dir: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (self.out_dir or Path(".")) / "checkpoints"
        self.reports_dir = (
            Path(reports_dir) if reports_dir is not None else (self.out_dir or Path(".")) / "reports"
        )
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.data = data
        self.tokenizer = tokenizer
        self.curriculum = curriculum
        self.mixture = mixture

        self.optimizer = build_optimizer(
            self.model, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas
        )
        self.ema: Optional[ModelEMA] = ModelEMA(self.model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None
        self.total_steps = planned_total_steps(
            cfg.total_tokens, cfg.micro_batch, cfg.grad_accum, cfg.seq_schedule
        )

        self.step = 0
        self.tokens_seen = 0
        self.elapsed_seconds = 0.0
        self.rng = np.random.default_rng(cfg.seed)

        # monitoring accumulators
        self._loss_ema: Optional[float] = None
        self._step_ce: Optional[float] = None
        self._dom_loss_sum: Dict[str, float] = {d: 0.0 for d in self.data.domains}
        self._dom_loss_count: Dict[str, int] = {d: 0 for d in self.data.domains}
        self._dom_window_sum: Dict[str, float] = {d: 0.0 for d in self.data.domains}
        self._dom_window_count: Dict[str, int] = {d: 0 for d in self.data.domains}
        self._last_domain_losses: Dict[str, float] = {}
        self.next_mixture_tokens: Optional[int] = (
            int(cfg.mixture_update_tokens) if cfg.mixture_update_tokens > 0 else None
        )
        self.next_probe_tokens: Optional[int] = (
            int(cfg.probe_every_tokens) if cfg.probe_every_tokens > 0 else None
        )
        self.probe_rotation = 0

        self.probe_bank: Optional[Dict[str, Any]] = None
        if self.curriculum is not None and self.tokenizer is not None:
            self.probe_bank = build_probe_bank(
                self.tokenizer,
                domains=self.curriculum.domains,
                buckets=self.curriculum.buckets,
                tasks_per_bucket=cfg.probe_tasks_per_bucket,
                max_prompt_tokens=cfg.probe_max_prompt_tokens,
                seed=cfg.probe_seed,
            )
        self._apply_weights()

    # ------------------------------------------------------------- utilities
    @property
    def latest_path(self) -> Path:
        return self.ckpt_dir / "latest.pt"

    def _append_jsonl(self, filename: str, obj: dict) -> None:
        path = self.reports_dir / filename
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _apply_weights(self) -> None:
        if self.mixture is not None:
            self.data.set_domain_weights(self.mixture.weights)
        if self.curriculum is not None:
            for d in self.data.domains:
                if d in self.curriculum.weights:
                    self.data.set_bucket_weights(d, self.curriculum.weights[d])

    def current_seq_len(self) -> int:
        progress = self.tokens_seen / max(1, self.cfg.total_tokens)
        seq = seq_len_for_progress(progress, self.cfg.seq_schedule)
        return int(min(seq, self.model.cfg.max_seq_len))

    def current_micro_batch(self, seq_len: int) -> int:
        base_seq = min(int(s) for _, s in self.cfg.seq_schedule)
        return effective_micro_batch(self.cfg.micro_batch, seq_len, base_seq)

    # ------------------------------------------------------------ checkpoints
    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        state = {
            "version": 1,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "total_steps": self.total_steps,
            "model_config": self.model.cfg.to_dict(),
            "train_config": self.cfg.to_dict(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "curriculum": self.curriculum.state_dict() if self.curriculum is not None else None,
            "mixture": self.mixture.state_dict() if self.mixture is not None else None,
            "rng_state": self.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            "trackers": {
                "elapsed_seconds": self.elapsed_seconds,
                "loss_ema": self._loss_ema,
                "next_mixture_tokens": self.next_mixture_tokens,
                "next_probe_tokens": self.next_probe_tokens,
                "probe_rotation": self.probe_rotation,
                "dom_loss_sum": dict(self._dom_loss_sum),
                "dom_loss_count": dict(self._dom_loss_count),
            },
        }
        torch.save(state, tmp)
        os.replace(tmp, path)
        return path

    def load_checkpoint(self, path: str | Path) -> dict:
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.ema is not None and state.get("ema") is not None:
            self.ema.load_state_dict(state["ema"])
        self.step = int(state.get("step", 0))
        self.tokens_seen = int(state.get("tokens_seen", 0))
        self.total_steps = int(state.get("total_steps", self.total_steps))
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if self.device.type == "cuda" and state.get("cuda_rng_state"):
            states = [s.cpu().to(torch.uint8) if torch.is_tensor(s) else s for s in state["cuda_rng_state"]]
            torch.cuda.set_rng_state_all(states)
        if self.curriculum is not None and state.get("curriculum"):
            self.curriculum.load_state_dict(state["curriculum"])
        if self.mixture is not None and state.get("mixture"):
            self.mixture.load_state_dict(state["mixture"])
        tr = state.get("trackers", {})
        self.elapsed_seconds = float(tr.get("elapsed_seconds", 0.0))
        self._loss_ema = tr.get("loss_ema")
        self.next_mixture_tokens = tr.get("next_mixture_tokens", self.next_mixture_tokens)
        self.next_probe_tokens = tr.get("next_probe_tokens", self.next_probe_tokens)
        self.probe_rotation = int(tr.get("probe_rotation", 0))
        for d in self.data.domains:
            self._dom_loss_sum[d] = float(tr.get("dom_loss_sum", {}).get(d, 0.0))
            self._dom_loss_count[d] = int(tr.get("dom_loss_count", {}).get(d, 0))
        self._apply_weights()
        return state

    def try_resume(self, resume: Any = "auto") -> bool:
        if resume in (None, False, "none"):
            return False
        if resume == "auto":
            if not self.latest_path.exists():
                return False
            self.load_checkpoint(self.latest_path)
            return True
        path = Path(resume)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        self.load_checkpoint(path)
        return True

    def _save_rolling(self) -> None:
        self.save_checkpoint(self.latest_path)
        archive = self.ckpt_dir / f"ckpt_{self.step:07d}.pt"
        self.save_checkpoint(archive)
        keep = max(0, int(self.cfg.keep_checkpoints))
        archives = sorted(self.ckpt_dir.glob("ckpt_*.pt"))
        if keep >= 0 and len(archives) > keep:
            for old in archives[: len(archives) - keep]:
                try:
                    old.unlink()
                except OSError:
                    pass

    # -------------------------------------------------------------- math bits
    @torch.no_grad()
    def _row_losses(self, logits: torch.Tensor, labels: torch.Tensor, chunk_tokens: int = 256) -> torch.Tensor:
        """Per-row mean cross-entropy [B] computed in sequence chunks."""
        B, T, V = logits.shape
        row_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
        for t0 in range(0, T, chunk_tokens):
            t1 = min(T, t0 + chunk_tokens)
            lg = logits[:, t0:t1, :].float().reshape(-1, V)
            lb = labels[:, t0:t1].reshape(-1)
            losses = F.cross_entropy(lg, lb, reduction="none")
            row_sum += losses.view(B, t1 - t0).sum(dim=1)
        return row_sum / max(1, T)

    # ------------------------------------------------------------- main step
    def train_step(self) -> dict:
        cfg = self.cfg
        self.model.train()
        seq_len = self.current_seq_len()
        micro_batch = self.current_micro_batch(seq_len)
        tokens_this_step = micro_batch * cfg.grad_accum * seq_len
        lr_mult = wsd_lr_multiplier(
            self.step, self.total_steps, cfg.warmup_frac, cfg.stable_frac, cfg.min_lr_frac
        )
        lr = cfg.lr * lr_mult
        set_optimizer_lr(self.optimizer, lr)
        self.optimizer.zero_grad(set_to_none=True)

        track_domains = (self.step % max(1, cfg.domain_loss_every_steps)) == 0
        use_amp = cfg.use_autocast and self.device.type == "cuda"
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
        )

        ce_sum = 0.0
        aux_sum = 0.0
        z_sum = 0.0
        dom_rows: List[Tuple[List[float], List[str]]] = []
        for _micro in range(cfg.grad_accum):
            batch, doms = self.data.sample_batch_with_domains(micro_batch, seq_len, self.rng)
            full = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
            x = full[:, :-1].contiguous()
            y = full[:, 1:].contiguous()
            with amp_ctx:
                logits, ce, aux, z = self.model(x, labels=y, return_logits=True)
                loss = (
                    ce
                    + self.model.cfg.aux_loss_coef * aux
                    + self.model.cfg.router_z_loss_coef * z
                ) / cfg.grad_accum
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss at step {self.step} (ce={float(ce):.4f})")
            loss.backward()
            ce_sum += float(ce.detach()) / cfg.grad_accum
            aux_sum += float(aux.detach()) / cfg.grad_accum
            z_sum += float(z.detach()) / cfg.grad_accum
            if track_domains:
                row = self._row_losses(logits, y).cpu().tolist()
                dom_rows.append((row, doms))
            del logits, ce, aux, z, loss, full, x, y

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        )
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.model)

        # domain loss tracking
        if track_domains:
            for row, doms in dom_rows:
                for val, d in zip(row, doms):
                    self._dom_loss_sum[d] = self._dom_loss_sum.get(d, 0.0) + float(val)
                    self._dom_loss_count[d] = self._dom_loss_count.get(d, 0) + 1
                    self._dom_window_sum[d] = self._dom_window_sum.get(d, 0.0) + float(val)
                    self._dom_window_count[d] = self._dom_window_count.get(d, 0) + 1

        self.step += 1
        self.tokens_seen += tokens_this_step
        self._step_ce = ce_sum
        self._loss_ema = ce_sum if self._loss_ema is None else 0.9 * self._loss_ema + 0.1 * ce_sum
        return {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "seq_len": seq_len,
            "micro_batch": micro_batch,
            "tokens_this_step": tokens_this_step,
            "lr": lr,
            "ce": ce_sum,
            "aux": aux_sum,
            "z": z_sum,
            "loss": ce_sum
            + self.model.cfg.aux_loss_coef * aux_sum
            + self.model.cfg.router_z_loss_coef * z_sum,
            "grad_norm": grad_norm,
        }

    # ------------------------------------------------------------- updates
    def _run_mixture_update(self) -> bool:
        if self.mixture is None:
            return False
        mean_losses: Dict[str, Optional[float]] = {}
        for d in self.mixture.domains:
            c = self._dom_loss_count.get(d, 0)
            mean_losses[d] = (self._dom_loss_sum.get(d, 0.0) / c) if c > 0 else None
        upd = self.mixture.update(mean_losses)
        entry = {
            "event": "mixture_update",
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            **upd,
        }
        self._append_jsonl("mixture_history.jsonl", entry)
        updated = bool(upd.get("updated"))
        if updated:
            self.data.set_domain_weights(self.mixture.weights)
            for d in self.data.domains:
                self._dom_loss_sum[d] = 0.0
                self._dom_loss_count[d] = 0
                self._dom_window_sum[d] = 0.0
                self._dom_window_count[d] = 0
        w = upd.get("weights_after", {})
        print(
            f"[mixture] step {self.step} tok {self.tokens_seen / 1e6:.1f}M "
            + " ".join(f"{d}={w.get(d, 0.0):.3f}" for d in self.mixture.domains)
            + ("" if updated else " (waiting for all domains)"),
            flush=True,
        )
        return updated

    def _run_probe(self, seq_len: int) -> None:
        if self.curriculum is None or self.tokenizer is None or self.probe_bank is None:
            return
        cfg = self.cfg
        domains = list(self.curriculum.domains)
        n = len(domains)
        k = min(n, max(1, int(cfg.probe_domains_per_probe)))
        if k >= n:
            todo = domains
        else:
            todo = [domains[(self.probe_rotation + i) % n] for i in range(k)]
            self.probe_rotation = (self.probe_rotation + k) % n
        max_prompt_tokens = min(
            int(seq_len) - int(cfg.probe_max_new_tokens),
            int(cfg.probe_max_prompt_tokens),
            int(self.model.cfg.max_seq_len) - int(cfg.probe_max_new_tokens),
        )
        max_prompt_tokens = max(8, max_prompt_tokens)
        t0 = time.time()
        entry: Dict[str, Any] = {
            "event": "curriculum_probe",
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "seq_len": seq_len,
            "max_prompt_tokens": max_prompt_tokens,
            "domains": {},
        }
        for d in todo:
            stats = probe_domain(
                self.model,
                self.tokenizer,
                self.probe_bank[d],
                max_prompt_tokens=max_prompt_tokens,
                max_new_tokens=cfg.probe_max_new_tokens,
                batch_size=cfg.probe_batch_size,
            )
            accs = {b: float(stats[b]["acc"]) for b in self.curriculum.buckets}
            totals = {b: int(stats[b]["total"]) for b in self.curriculum.buckets}
            upd = self.curriculum.update_domain(d, accs)
            entry["domains"][d] = {"total": totals, **upd}
        entry["probe_seconds"] = round(time.time() - t0, 3)
        self._apply_weights()
        self._append_jsonl("curriculum_history.jsonl", entry)
        parts = []
        for d in todo:
            a = entry["domains"][d]["accuracies"]
            parts.append(d + ":" + "/".join(f"{a[b]:.2f}" for b in self.curriculum.buckets))
        print(
            f"[probe] step {self.step} tok {self.tokens_seen / 1e6:.1f}M "
            + " ".join(parts)
            + f" ({entry['probe_seconds']:.1f}s)",
            flush=True,
        )

    # ------------------------------------------------------------------ train
    def train(
        self,
        max_steps: Optional[int] = None,
        stop_at_tokens: Optional[int] = None,
    ) -> None:
        cfg = self.cfg
        stop_tokens = int(stop_at_tokens if stop_at_tokens is not None else cfg.total_tokens)
        start_step = self.step
        t_start = time.time()
        base_elapsed = self.elapsed_seconds
        last_seq_len = self.current_seq_len()
        last_log_time = time.time()
        last_log_tokens = self.tokens_seen
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        while self.tokens_seen < stop_tokens and (max_steps is None or self.step < max_steps):
            t_step = time.time()
            stats = self.train_step()
            step_dt = max(1e-6, time.time() - t_step)

            # scheduled adaptation / probing
            if self.next_mixture_tokens is not None and self.tokens_seen >= self.next_mixture_tokens:
                updated = self._run_mixture_update()
                if updated:
                    while self.next_mixture_tokens <= self.tokens_seen:
                        self.next_mixture_tokens += max(1, int(cfg.mixture_update_tokens))
                else:
                    self.next_mixture_tokens = self.tokens_seen + 500_000
            if self.next_probe_tokens is not None and self.tokens_seen >= self.next_probe_tokens:
                self._run_probe(stats["seq_len"])
                while self.next_probe_tokens <= self.tokens_seen:
                    self.next_probe_tokens += max(1, int(cfg.probe_every_tokens))
                    if self.next_probe_tokens <= 0:  # pragma: no cover - defensive
                        break

            # logging
            is_log = (self.step % max(1, cfg.log_every_steps) == 0) or (
                self.tokens_seen >= stop_tokens
            ) or (max_steps is not None and self.step >= max_steps)
            if is_log:
                now = time.time()
                elapsed = base_elapsed + (now - t_start)
                self.elapsed_seconds = elapsed
                interval_tokens = self.tokens_seen - last_log_tokens
                interval_s = max(1e-6, now - last_log_time)
                tok_per_s = interval_tokens / interval_s
                progress = self.tokens_seen / max(1, cfg.total_tokens)
                remaining = max(0, stop_tokens - self.tokens_seen)
                eta_s = remaining / max(1e-9, self.tokens_seen / max(1e-9, elapsed)) if self.tokens_seen > 0 else 0.0
                dom_loss = {
                    d: round(self._dom_window_sum[d] / self._dom_window_count[d], 4)
                    for d in self.data.domains
                    if self._dom_window_count.get(d, 0) > 0
                }
                if stats["seq_len"] != last_seq_len:
                    print(
                        f"[pretrain] sequence length -> {stats['seq_len']} at step {self.step} "
                        f"(tokens {self.tokens_seen / 1e6:.1f}M)",
                        flush=True,
                    )
                    last_seq_len = stats["seq_len"]
                full_loss = (
                    stats["ce"]
                    + self.model.cfg.aux_loss_coef * stats["aux"]
                    + self.model.cfg.router_z_loss_coef * stats["z"]
                )
                rec = {
                    "event": "train",
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "progress": round(progress, 6),
                    "seq_len": stats["seq_len"],
                    "micro_batch": stats["micro_batch"],
                    "lr": stats["lr"],
                    "ce": round(stats["ce"], 5),
                    "aux": round(stats["aux"], 5),
                    "z": round(stats["z"], 6),
                    "loss": round(full_loss, 5),
                    "loss_ema": round(float(self._loss_ema or 0.0), 5),
                    "grad_norm": round(stats["grad_norm"], 5),
                    "step_ms": round(step_dt * 1000.0, 1),
                    "tok_per_s": round(tok_per_s, 1),
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": round(eta_s, 1),
                    "domain_loss": dom_loss,
                }
                self._append_jsonl("train_log.jsonl", rec)
                dom_str = " ".join(f"{d[0]}:{v:.2f}" for d, v in dom_loss.items())
                line = (
                    f"[pretrain] step {self.step:6d}/{self.total_steps} "
                    f"tok {self.tokens_seen / 1e6:6.1f}M/{stop_tokens / 1e6:.1f}M ({progress * 100:5.1f}%) "
                    f"seq {stats['seq_len']:4d} loss {full_loss:.4f} ce {stats['ce']:.4f} "
                    f"aux {stats['aux']:.3f} z {stats['z']:.4f} | lr {stats['lr']:.2e} "
                    f"gn {stats['grad_norm']:.2f} | {tok_per_s / 1e3:5.1f}k tok/s | "
                    f"elapsed {elapsed / 60:.1f}m eta {eta_s / 60:.1f}m"
                )
                if dom_str:
                    line += f" | dom {dom_str}"
                print(line, flush=True)
                last_log_time = now
                last_log_tokens = self.tokens_seen

            # checkpointing
            if cfg.ckpt_every_steps > 0 and self.step % cfg.ckpt_every_steps == 0:
                self.elapsed_seconds = base_elapsed + (time.time() - t_start)
                self._save_rolling()

        self.elapsed_seconds = base_elapsed + (time.time() - t_start)
        if self.step > start_step:
            self.save_checkpoint(self.latest_path)
        print(
            f"[pretrain] done: step {self.step}, tokens {self.tokens_seen / 1e6:.2f}M, "
            f"elapsed {self.elapsed_seconds / 60:.1f}m",
            flush=True,
        )
