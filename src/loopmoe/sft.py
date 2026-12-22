"""Instruction tuning (SFT) data pipeline and trainer for LoopMoE.

The canonical training format matches the synthetic pretraining streams::

    ### Instruction:
    <instruction>

    ### Response:
    <response><eos>

Tool-use examples add a short tools block after the instruction and train the
model to emit a ``TOOL: <name>(<arg>)`` line, followed (in separate follow-up
examples whose prompt carries the ``OBSERVATION:`` line) by the final answer.

Everything here is from scratch: our BPE tokenizer, our dataset assembly and a
small loop over the same ``LoopMoE`` model, optimizer helpers and EMA.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .optim import ModelEMA, build_optimizer, set_optimizer_lr, wsd_lr_multiplier
from .synthetic import registry
from .tools import call_tool

_ROOT = Path(__file__).resolve().parents[2]
LOOKUP_PATH = _ROOT / "data" / "lookup.json"

PLAIN_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
TOOLS_BLOCK = (
    "Tools: CALC(expression), RUN_PY(code), word_count(text), unit_convert(value from_unit to_unit), "
    "date(YYYY-MM-DD[, YYYY-MM-DD]), lookup(topic), search_wiki(query), search_code(query), "
    "search_science(query), search_books(query), search_general_qa(query)\n"
    "To call a tool write a line like: TOOL: CALC(12 + 7 * 3)\n"
)
TOOL_TEMPLATE = "### Instruction:\n{instruction}\n" + TOOLS_BLOCK + "\n### Response:\n"


# ------------------------------------------------------------------ templates
def prompt_text(instruction: str, prompt_kind: str = "plain", context: str = "") -> str:
    """Render the prompt prefix for one example (up to and including response start)."""
    tmpl = TOOL_TEMPLATE if prompt_kind == "tools" else PLAIN_TEMPLATE
    text = tmpl.format(instruction=str(instruction).strip())
    if context:
        text += context if context.endswith("\n") else context + "\n"
    return text


def encode_example(tokenizer, example: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    """Tokenize one raw example into ``(prompt_ids, response_ids_with_eos)``."""
    prompt = prompt_text(
        example["instruction"], example.get("prompt_kind", "plain"), example.get("context", "")
    )
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(str(example["response"]).strip())
    eos_id = getattr(tokenizer, "eos_id", None)
    if eos_id is not None:
        response_ids.append(int(eos_id))
    return prompt_ids, response_ids


# ------------------------------------------------------------ tool examples
_WORDS = [
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "cat", "bird",
    "river", "mountain", "garden", "window", "school", "music", "silver", "golden",
    "happy", "quiet", "brave", "clever", "yellow", "green", "small", "bright", "little",
    "runs", "reads", "sings", "writes", "plays", "walks", "looks", "finds", "keeps",
    "book", "table", "chair", "house", "street", "friend", "pencil", "flower", "cloud",
]

_UNIT_PAIRS = [
    ("km", "mi"), ("mi", "km"), ("m", "ft"), ("ft", "m"), ("cm", "in"), ("in", "cm"),
    ("km", "m"), ("m", "km"), ("yd", "m"), ("m", "yd"),
    ("kg", "lb"), ("lb", "kg"), ("g", "oz"), ("oz", "g"), ("kg", "g"), ("g", "kg"),
    ("h", "min"), ("min", "h"), ("min", "s"), ("s", "min"), ("day", "h"), ("h", "day"),
    ("l", "gal"), ("gal", "l"), ("l", "ml"), ("ml", "l"),
    ("c", "f"), ("f", "c"), ("c", "k"), ("k", "c"),
]


def _load_lookup_topics(max_value_len: int = 220) -> List[Tuple[str, str]]:
    try:
        with open(LOOKUP_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    items = [
        (str(k), str(v))
        for k, v in data.items()
        if 2 <= len(str(k)) <= 60 and 2 <= len(str(v)) <= max_value_len
    ]
    return items


def _rand_calc_expr(rng: random.Random) -> str:
    form = rng.randrange(7)
    a, b, c, d = (rng.randint(2, 29) for _ in range(4))
    if form == 0:
        return f"{a} + {b} * {c}"
    if form == 1:
        return f"({a} + {b}) * {c}"
    if form == 2:
        c2 = rng.randint(1, max(1, a * b - 1))
        return f"{a} * {b} - {c2}"
    if form == 3:
        hi, lo = max(a, b), min(a, b)
        if hi == lo:
            hi += 3
        return f"({hi} - {lo}) + {c} * {d}"
    if form == 4:
        return f"{a} * ({b} + {c}) - {d}"
    if form == 5:
        return f"{a} * {b} + {c} * {d}"
    return f"({a} + {b} + {c}) * {d}"


def make_tool_examples(
    scenarios: int,
    seed: int = 777,
    calc_share: float = 0.36,
    word_share: float = 0.16,
    unit_share: float = 0.20,
    date_share: float = 0.18,
) -> List[Dict[str, Any]]:
    """Generate paired tool-call / post-observation examples (2 per scenario)."""
    rng = random.Random(seed)
    lookup_topics = _load_lookup_topics()
    examples: List[Dict[str, Any]] = []

    import datetime as _dt

    d0 = _dt.date(2020, 1, 1)
    span_days = (_dt.date(2036, 1, 1) - d0).days

    def add_pair(tool: str, arg: str, instruction: str, final_fmt: str) -> None:
        clean_instr = instruction.replace("\n", " ").strip()
        call_line = f"TOOL: {tool}({arg})"
        observation = call_tool(tool, arg)
        if not observation or observation.startswith("ERROR"):
            return
        examples.append(
            {
                "instruction": clean_instr,
                "prompt_kind": "tools",
                "context": "",
                "response": call_line,
                "category": f"tool_{tool}",
                "domain": "instruct",
                "source": "tool_call",
            }
        )
        final = final_fmt.format(res=observation)
        examples.append(
            {
                "instruction": clean_instr,
                "prompt_kind": "tools",
                "context": f"{call_line}\nOBSERVATION: {observation}",
                "response": final,
                "category": f"tool_{tool}_answer",
                "domain": "instruct",
                "source": "tool_answer",
            }
        )

    for _ in range(max(1, int(scenarios))):
        r = rng.random()
        if r < calc_share or not lookup_topics:
            expr = _rand_calc_expr(rng)
            res = call_tool("CALC", expr)
            if res.startswith("ERROR"):
                continue
            tmpl = rng.choice(
                [
                    "Compute {e}.",
                    "What is {e}?",
                    "Evaluate {e}.",
                    "Calculate the value of {e}.",
                ]
            )
            instr = tmpl.format(e=expr)
            add_pair("CALC", expr, instr, "#### {res}")
        elif r < calc_share + word_share:
            n = rng.randint(3, 10)
            words = [rng.choice(_WORDS) for _ in range(n)]
            sentence = " ".join(words) + "."
            instr = rng.choice(
                [
                    'Count the words in this sentence: "{s}"',
                    'How many words are in this sentence: "{s}"',
                ]
            ).format(s=sentence)
            add_pair("word_count", sentence, instr, "Answer: {res}")
        elif r < calc_share + word_share + unit_share:
            src, dst = rng.choice(_UNIT_PAIRS)
            value = rng.randint(1, 250)
            instr = f"Convert {value} {src} to {dst}."
            add_pair("unit_convert", f"{value} {src} {dst}", instr, "Answer: {res}")
        elif r < calc_share + word_share + unit_share + date_share:
            if rng.random() < 0.7:
                d = d0 + _dt.timedelta(days=rng.randrange(span_days))
                ds = d.isoformat()
                instr = rng.choice(
                    ["What weekday is {d}?", "What day of the week is {d}?", "Which weekday is {d}?"]
                ).format(d=ds)
                add_pair("date", ds, instr, "Answer: {res}")
            else:
                d1 = d0 + _dt.timedelta(days=rng.randrange(span_days))
                d2 = d0 + _dt.timedelta(days=rng.randrange(span_days))
                instr = f"How many days are between {d1.isoformat()} and {d2.isoformat()}?"
                add_pair("date", f"{d1.isoformat()}, {d2.isoformat()}", instr, "Answer: {res}")
        else:
            topic, value = rng.choice(lookup_topics)
            tmpl = rng.choice(["What is {t}?", "Look up {t}.", "Tell me about {t}."])
            instr = tmpl.format(t=topic)
            add_pair("lookup", topic, instr, "Answer: {res}")
    return examples


# ------------------------------------------------------------------ data sets
def clean_gsm8k_answer(answer: str) -> str:
    """Remove GSM8K's ``<<calc>>`` annotations and normalise whitespace."""
    text = str(answer).replace("\r\n", "\n")
    text = re.sub(r"<<[^>]*>>", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def examples_from_gsm8k_pairs(pairs: Iterable[Tuple[str, str]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for q, a in pairs:
        q = str(q).strip()
        a = clean_gsm8k_answer(a)
        if not q or not a:
            continue
        if "####" not in a:
            m = re.findall(r"-?\d[\d,]*\.?\d*", a.replace(",", ""))
            if m:
                a = a + f"\n#### {m[-1].replace(',', '')}"
        out.append(
            {
                "instruction": q,
                "prompt_kind": "plain",
                "context": "",
                "response": a,
                "category": "gsm8k",
                "domain": "math",
                "source": "gsm8k-train",
            }
        )
    return out


def load_gsm8k_pairs(path: str | Path) -> List[Tuple[str, str]]:
    """Read ``(question, answer)`` pairs from a GSM8K parquet or JSONL file."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(p)
        cols = [c for c in ("question", "answer") if c in pf.schema_arrow.names]
        if len(cols) < 2:
            raise ValueError(f"{p} does not contain question/answer columns")
        pairs: List[Tuple[str, str]] = []
        for batch in pf.iter_batches(batch_size=256, columns=["question", "answer"]):
            qs = batch.column(0).to_pylist()
            ans = batch.column(1).to_pylist()
            pairs.extend((str(q), str(a)) for q, a in zip(qs, ans) if q and a)
        return pairs
    pairs = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            q = d.get("question") or d.get("prompt") or ""
            a = d.get("answer") or d.get("response") or ""
            if q and a:
                pairs.append((str(q), str(a)))
    return pairs


def examples_from_smoltalk(
    count: int, seed: int = 0, names: Sequence[str] = ("everyday-conversations", "openhermes-100k")
) -> List[Dict[str, Any]]:
    """Single-turn user->assistant examples from local SmolTalk subsets."""
    from .sources import smoltalk_conversations

    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    try:
        for name in names:
            convs = list(smoltalk_conversations(name))
            rng.shuffle(convs)
            for msgs in convs:
                if len(out) >= count:
                    break
                user = None
                assistant = None
                for m in msgs:
                    if m["role"] == "user" and user is None and assistant is None:
                        user = m["content"]
                    elif m["role"] == "assistant" and user is not None and assistant is None:
                        assistant = m["content"]
                        break
                if not user or not assistant:
                    continue
                if len(user) > 1500 or len(assistant) > 4000:
                    continue
                out.append(
                    {
                        "instruction": user,
                        "prompt_kind": "plain",
                        "context": "",
                        "response": assistant,
                        "category": "smoltalk_chat",
                        "domain": "instruct",
                        "source": "smoltalk",
                    }
                )
    except Exception as exc:  # pragma: no cover - optional download
        print(f"[sft] warning: could not read smoltalk ({exc})", flush=True)
    return out


def load_examples_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def save_examples_jsonl(path: str | Path, examples: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n += 1
    return n


def tokenize_examples(
    tokenizer,
    examples: Sequence[Dict[str, Any]],
    max_seq_len: int = 1024,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Tokenize raw examples, dropping ones longer than ``max_seq_len``."""
    items: List[Dict[str, Any]] = []
    dropped = 0
    for i, ex in enumerate(examples):
        prompt_ids, response_ids = encode_example(tokenizer, ex)
        if len(prompt_ids) < 1 or len(response_ids) < 2:
            dropped += 1
            continue
        if len(prompt_ids) + len(response_ids) - 1 > max_seq_len:
            dropped += 1
            continue
        items.append(
            {
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "category": ex.get("category", ""),
                "domain": ex.get("domain", ""),
                "source": ex.get("source", ""),
            }
        )
        if verbose and (i + 1) % 20000 == 0:
            print(f"[sft] tokenized {i + 1}/{len(examples)}", flush=True)
    stats = {
        "examples": len(examples),
        "kept": len(items),
        "dropped_too_long": dropped,
        "prompt_tokens": sum(len(it["prompt_ids"]) for it in items),
        "response_tokens": sum(len(it["response_ids"]) for it in items),
    }
    return items, stats


class SFTDataset:
    """Tokenized instruction examples with length-bucketed gradient batches."""

    def __init__(self, items: Sequence[Dict[str, Any]], pad_id: int = 0):
        if not items:
            raise ValueError("SFTDataset needs at least one example")
        self.items: List[Dict[str, Any]] = list(items)
        self.pad_id = int(pad_id)
        self.lengths = [len(it["prompt_ids"]) + len(it["response_ids"]) - 1 for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def make_epoch_batches(
        self,
        max_tokens: int = 4096,
        max_batch: int = 32,
        seed: int = 0,
    ) -> List[List[int]]:
        """Pack indices into batches whose padded token count fits ``max_tokens``."""
        rng = random.Random(seed)
        order = sorted(range(len(self.items)), key=lambda i: (self.lengths[i], rng.random()))
        batches: List[List[int]] = []
        cur: List[int] = []
        cur_len = 0
        for idx in order:
            n = self.lengths[idx]
            new_len = max(cur_len, n)
            if cur and (new_len * (len(cur) + 1) > max_tokens or len(cur) >= max_batch):
                batches.append(cur)
                cur = []
                cur_len = 0
                new_len = n
            cur.append(idx)
            cur_len = new_len
        if cur:
            batches.append(cur)
        # Shuffle batch order; within a batch shuffle example order.
        rng.shuffle(batches)
        for b in batches:
            rng.shuffle(b)
        return batches

    def collate(self, indices: Sequence[int], device: Optional[torch.device] = None):
        """Return ``(input_ids, labels, actual_tokens, supervised_tokens)`` tensors."""
        B = len(indices)
        L = max(self.lengths[i] for i in indices)
        x = torch.full((B, L), self.pad_id, dtype=torch.long)
        y = torch.full((B, L), -100, dtype=torch.long)
        actual = 0
        supervised = 0
        for row, idx in enumerate(indices):
            it = self.items[idx]
            p = it["prompt_ids"]
            r = it["response_ids"]
            full = p + r
            n = len(full) - 1
            x[row, :n] = torch.tensor(full[:-1], dtype=torch.long)
            lab = [-100] * len(p) + list(r)
            # lab has length P+R = n+1; aligned labels are full[1:].
            y[row, :n] = torch.tensor(lab[1:], dtype=torch.long)
            actual += n
            supervised += len(r)
        if device is not None:
            x = x.to(device)
            y = y.to(device)
        return x, y, actual, supervised

    def summary(self) -> Dict[str, Any]:
        by_domain: Dict[str, int] = {}
        by_source: Dict[str, int] = {}
        for it in self.items:
            by_domain[it["domain"]] = by_domain.get(it["domain"], 0) + 1
            by_source[it["source"]] = by_source.get(it["source"], 0) + 1
        return {
            "examples": len(self.items),
            "tokens": sum(self.lengths),
            "response_tokens": sum(len(it["response_ids"]) for it in self.items),
            "by_domain": by_domain,
            "by_source": by_source,
        }


# ------------------------------------------------------------------ config
@dataclass
class SFTConfig:
    epochs: int = 2
    max_tokens_per_batch: int = 4096
    max_batch: int = 32
    grad_accum: int = 2
    lr: float = 6e-4
    min_lr_frac: float = 0.10
    warmup_frac: float = 0.03
    stable_frac: float = 0.30
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    ema_decay: float = 0.99
    log_every_steps: int = 20
    ckpt_every_steps: int = 500
    keep_checkpoints: int = 2
    seed: int = 2026
    use_autocast: bool = True
    log_name: str = "sft_log.jsonl"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d


# ------------------------------------------------------------------ trainer
class SFTTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        dataset: SFTDataset,
        cfg: SFTConfig,
        ckpt_dir: str | Path = "checkpoints/sft",
        reports_dir: str | Path = "reports",
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset
        self.ckpt_dir = Path(ckpt_dir)
        self.reports_dir = Path(reports_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = build_optimizer(
            self.model, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas
        )
        self.ema: Optional[ModelEMA] = ModelEMA(self.model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None
        self.batches_per_epoch = len(
            dataset.make_epoch_batches(cfg.max_tokens_per_batch, cfg.max_batch, seed=cfg.seed)
        )
        self.steps_per_epoch = self.batches_per_epoch // max(1, cfg.grad_accum)
        self.total_steps = max(1, self.steps_per_epoch * max(1, cfg.epochs))
        self.step = 0
        self.epoch = 0
        self.step_in_epoch = 0
        self.tokens_seen = 0
        self.examples_seen = 0
        self.elapsed_seconds = 0.0
        self._rng = random.Random(cfg.seed)

    # ---------------------------------------------------------------- helpers
    @property
    def latest_path(self) -> Path:
        return self.ckpt_dir / "latest.pt"

    def _append_jsonl(self, name: str, obj: dict) -> None:
        with open(self.reports_dir / name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        state = {
            "version": 1,
            "kind": "sft",
            "step": self.step,
            "epoch": self.epoch,
            "step_in_epoch": self.step_in_epoch,
            "tokens_seen": self.tokens_seen,
            "examples_seen": self.examples_seen,
            "total_steps": self.total_steps,
            "model_config": self.model.cfg.to_dict(),
            "sft_config": self.cfg.to_dict(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "rng": self._rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            "trackers": {"elapsed_seconds": self.elapsed_seconds},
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
        self.epoch = int(state.get("epoch", 0))
        self.step_in_epoch = int(state.get("step_in_epoch", 0))
        self.tokens_seen = int(state.get("tokens_seen", 0))
        self.examples_seen = int(state.get("examples_seen", 0))
        self.total_steps = int(state.get("total_steps", self.total_steps))
        if "rng" in state:
            self._rng.setstate(state["rng"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        tr = state.get("trackers", {})
        self.elapsed_seconds = float(tr.get("elapsed_seconds", 0.0))
        return state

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

    # ------------------------------------------------------------------ step
    def train_step(self, micro_batches: Sequence[List[int]]) -> Dict[str, Any]:
        cfg = self.cfg
        self.model.train()
        lr_mult = wsd_lr_multiplier(
            self.step, self.total_steps, cfg.warmup_frac, cfg.stable_frac, cfg.min_lr_frac
        )
        lr = cfg.lr * lr_mult
        set_optimizer_lr(self.optimizer, lr)
        self.optimizer.zero_grad(set_to_none=True)
        use_amp = cfg.use_autocast and self.device.type == "cuda"
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else contextlib.nullcontext()
        )

        ce_sum = 0.0
        aux_sum = 0.0
        z_sum = 0.0
        tokens_step = 0
        examples_step = 0
        n_micro = max(1, len(micro_batches))
        for idxs in micro_batches:
            x, y, actual, supervised = self.dataset.collate(idxs, device=self.device)
            tokens_step += actual
            examples_step += len(idxs)
            with amp_ctx:
                _logits, ce, aux, z = self.model(x, labels=y)
                loss = (
                    ce
                    + self.model.cfg.aux_loss_coef * aux
                    + self.model.cfg.router_z_loss_coef * z
                ) / n_micro
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    f"non-finite SFT loss at step {self.step} (ce={float(ce):.4f})"
                )
            loss.backward()
            ce_sum += float(ce.detach()) / n_micro
            aux_sum += float(aux.detach()) / n_micro
            z_sum += float(z.detach()) / n_micro
            del x, y, _logits, ce, aux, z, loss
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip))
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.model)
        self.step += 1
        self.step_in_epoch += 1
        self.tokens_seen += tokens_step
        self.examples_seen += examples_step
        return {
            "step": self.step,
            "epoch": self.epoch,
            "step_in_epoch": self.step_in_epoch,
            "tokens_step": tokens_step,
            "examples_step": examples_step,
            "lr": lr,
            "ce": ce_sum,
            "aux": aux_sum,
            "z": z_sum,
            "loss": ce_sum
            + self.model.cfg.aux_loss_coef * aux_sum
            + self.model.cfg.router_z_loss_coef * z_sum,
            "grad_norm": grad_norm,
        }

    # ------------------------------------------------------------------ loop
    def train(self, max_steps: Optional[int] = None) -> None:
        cfg = self.cfg
        start_step = self.step
        t_start = time.time()
        base_elapsed = self.elapsed_seconds
        last_log = time.time()
        last_tokens = self.tokens_seen
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        stop = False
        start_epoch = self.epoch
        for epoch in range(start_epoch, cfg.epochs):
            if stop:
                break
            self.epoch = epoch
            batches = self.dataset.make_epoch_batches(
                cfg.max_tokens_per_batch, cfg.max_batch, seed=cfg.seed + epoch
            )
            usable = (len(batches) // max(1, cfg.grad_accum)) * max(1, cfg.grad_accum)
            skip_steps = self.step_in_epoch if epoch == start_epoch else 0
            if skip_steps == 0:
                self.step_in_epoch = 0
            first = skip_steps * cfg.grad_accum
            for i in range(first, usable, cfg.grad_accum):
                if max_steps is not None and self.step >= max_steps:
                    stop = True
                    break
                t_step = time.time()
                stats = self.train_step(batches[i : i + cfg.grad_accum])
                step_dt = max(1e-6, time.time() - t_step)
                is_log = (
                    self.step % max(1, cfg.log_every_steps) == 0
                    or (max_steps is not None and self.step >= max_steps)
                )
                if is_log:
                    now = time.time()
                    elapsed = base_elapsed + (now - t_start)
                    self.elapsed_seconds = elapsed
                    dt = max(1e-6, now - last_log)
                    tok_s = (self.tokens_seen - last_tokens) / dt
                    rec = {
                        "event": "sft",
                        "step": self.step,
                        "total_steps": self.total_steps,
                        "epoch": epoch + 1,
                        "step_in_epoch": self.step_in_epoch,
                        "examples_seen": self.examples_seen,
                        "tokens_seen": self.tokens_seen,
                        "lr": round(stats["lr"], 8),
                        "ce": round(stats["ce"], 5),
                        "aux": round(stats["aux"], 5),
                        "z": round(stats["z"], 6),
                        "loss": round(stats["loss"], 5),
                        "grad_norm": round(stats["grad_norm"], 5),
                        "step_ms": round(step_dt * 1000.0, 1),
                        "tok_per_s": round(tok_s, 1),
                        "elapsed_s": round(elapsed, 1),
                    }
                    self._append_jsonl(cfg.log_name, rec)
                    print(
                        f"[sft] step {self.step:5d}/{self.total_steps} epoch {epoch + 1}/{cfg.epochs} "
                        f"ex {self.examples_seen:6d} loss {stats['loss']:.4f} ce {stats['ce']:.4f} "
                        f"aux {stats['aux']:.3f} | lr {stats['lr']:.2e} gn {stats['grad_norm']:.2f} | "
                        f"{tok_s / 1e3:5.1f}k tok/s | elapsed {elapsed / 60:.1f}m",
                        flush=True,
                    )
                    last_log = now
                    last_tokens = self.tokens_seen
                if cfg.ckpt_every_steps > 0 and self.step % cfg.ckpt_every_steps == 0:
                    self.elapsed_seconds = base_elapsed + (time.time() - t_start)
                    self._save_rolling()
            if stop:
                break
            self.step_in_epoch = 0
            self.epoch = epoch + 1
            self.elapsed_seconds = base_elapsed + (time.time() - t_start)
            print(
                f"[sft] finished epoch {epoch + 1}/{cfg.epochs} at step {self.step} "
                f"(elapsed {self.elapsed_seconds / 60:.1f}m)",
                flush=True,
            )

        self.elapsed_seconds = base_elapsed + (time.time() - t_start)
        if self.step > start_step or not self.latest_path.exists():
            self.save_checkpoint(self.latest_path)
        print(
            f"[sft] done: step {self.step}, examples {self.examples_seen}, "
            f"tokens {self.tokens_seen / 1e6:.2f}M, elapsed {self.elapsed_seconds / 60:.1f}m",
            flush=True,
        )
