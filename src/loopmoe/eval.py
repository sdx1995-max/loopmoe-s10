"""Held-out evaluation, loop ablation, checkpoint soup and self-consistency.

All evaluation tasks come from fresh synthetic seeds (never the training
probe seed), GSM8K's official test split and deterministic exact-match
answer extraction (see :mod:`loopmoe.adaptive`).
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .adaptive import (
    DIFFICULTY_BUCKETS,
    PROBE_CATEGORIES,
    build_probe_bank,
    exact_match,
    extract_answer,
    normalize_answer,
)
from .config import ModelConfig

EVAL_SEED = 90210
ANSWER_RE = re.compile(r"(?:####|Answer:)[ \t]*([^\n]+)")

# A few open-ended instruct / chat-style probes generated held-out at eval time.


def _clean_number(s: str) -> str:
    s = normalize_answer(s).replace(",", "").replace("$", "")
    s = re.sub(r"\s+", "", s)
    try:
        f = float(s)
        if math.isfinite(f) and abs(f - round(f)) < 1e-9:
            return str(int(round(f)))
        return f"{f:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def numeric_match(pred: str, gold: str) -> bool:
    a, b = _clean_number(pred), _clean_number(gold)
    if a == b and a != "":
        return True
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    except ValueError:
        return False


# ------------------------------------------------------------ generic sampling
@torch.no_grad()
def generate_texts(
    model,
    tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int = 64,
    batch_size: int = 16,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    seed: int = 0,
    max_prompt_tokens: Optional[int] = None,
    sort_by_length: bool = True,
) -> List[Dict[str, Any]]:
    """Generate one completion per prompt string (greedy when temperature <= 0)."""
    pad_id = getattr(tokenizer, "pad_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0
    eos_id = getattr(tokenizer, "eos_id", None)
    eos_id = int(eos_id) if eos_id is not None else None
    device = next(model.parameters()).device
    max_seq = int(model.cfg.max_seq_len)
    encoded = [tokenizer.encode(p) for p in prompts]
    results: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    order = list(range(len(prompts)))
    if sort_by_length:
        order.sort(key=lambda i: len(encoded[i]))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            chunk = [i for i in idxs if encoded[i]]
            if not chunk:
                for i in idxs:
                    results[i] = {"prompt_ids": 0, "text": "", "ids": [], "truncated": True}
                continue
            lens = [len(encoded[i]) for i in chunk]
            max_len = max(lens)
            if max_prompt_tokens is not None and max_len > max_prompt_tokens:
                # split into keep/drop to avoid huge pads
                keep = [(i, l) for i, l in zip(chunk, lens) if l <= max_prompt_tokens]
                for i, l in zip(chunk, lens):
                    if l > max_prompt_tokens:
                        results[i] = {"prompt_ids": l, "text": "", "ids": [], "truncated": True}
                if not keep:
                    continue
                chunk = [i for i, _ in keep]
                lens = [l for _, l in keep]
                max_len = max(lens)
            room = max_seq - max_len
            mnew = max(0, min(int(max_new_tokens), room))
            if mnew <= 0:
                for i, l in zip(chunk, lens):
                    results[i] = {"prompt_ids": l, "text": "", "ids": [], "truncated": True}
                continue
            B = len(chunk)
            ids = torch.full((B, max_len), pad_id, dtype=torch.long)
            mask = torch.zeros((B, max_len), dtype=torch.bool)
            for r, (i, l) in enumerate(zip(chunk, lens)):
                ids[r, max_len - l :] = torch.tensor(encoded[i], dtype=torch.long)
                mask[r, max_len - l :] = True
            out_ids, out_mask = model.generate_batch(
                ids.to(device),
                attention_mask=mask.to(device),
                max_new_tokens=mnew,
                eos_id=eos_id,
                pad_id=pad_id,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=gen,
            )
            rows = out_ids.cpu().tolist()
            mrows = out_mask.cpu().tolist()
            for i, l, row, mrow in zip(chunk, lens, rows, mrows):
                gen_ids: List[int] = []
                finished = False
                for tid, valid in zip(row, mrow):
                    if not valid:
                        break
                    if eos_id is not None and int(tid) == eos_id:
                        finished = True
                        break
                    gen_ids.append(int(tid))
                text = tokenizer.decode(gen_ids)
                results[i] = {
                    "prompt_ids": l,
                    "text": text,
                    "ids": gen_ids,
                    "truncated": (not finished) and len(gen_ids) >= mnew,
                }
    finally:
        model.train(was_training)
    return [r if r is not None else {"prompt_ids": 0, "text": "", "ids": [], "truncated": True} for r in results]


# --------------------------------------------------------- synthetic eval set
def build_eval_bank(
    tokenizer,
    domains: Optional[Iterable[str]] = None,
    tasks_per_bucket: int = 24,
    seed: int = EVAL_SEED,
    max_prompt_tokens: int = 180,
    buckets: Sequence[str] = DIFFICULTY_BUCKETS,
) -> Dict[str, Dict[str, List[Any]]]:
    """Held-out synthetic tasks (fresh seed, so different from training probes)."""
    return build_probe_bank(
        tokenizer,
        domains=domains,
        buckets=buckets,
        tasks_per_bucket=tasks_per_bucket,
        max_prompt_tokens=max_prompt_tokens,
        seed=seed,
    )


def eval_synthetic(
    model,
    tokenizer,
    bank: Dict[str, Dict[str, List[Any]]],
    max_new_tokens: int = 80,
    batch_size: int = 24,
    max_prompt_tokens: Optional[int] = None,
    return_predictions: bool = False,
    buckets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Greedy evaluation of the model on a probe-style bank."""
    out: Dict[str, Any] = {"domains": {}, "overall": {}, "predictions": []}
    all_c = 0
    all_n = 0
    for domain, domain_bank in bank.items():
        blist = list(buckets) if buckets is not None else list(domain_bank.keys())
        dom_stats = {b: {"correct": 0, "total": 0} for b in blist}
        by_cat: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for b in blist:
            tasks = list(domain_bank.get(b, []))
            if not tasks:
                continue
            prompts = [t.prompt for t in tasks]
            gens = generate_texts(
                model, tokenizer, prompts,
                max_new_tokens=max_new_tokens, batch_size=batch_size,
                temperature=0.0, max_prompt_tokens=max_prompt_tokens,
            )
            for t, g in zip(tasks, gens):
                if g["truncated"] and not g["ids"]:
                    continue
                text = g["text"]
                pred = extract_answer(text)
                ok = exact_match(pred, t.answer)
                dom_stats[b]["total"] += 1
                dom_stats[b]["correct"] += int(ok)
                by_cat[t.category][0] += int(ok)
                by_cat[t.category][1] += 1
                if return_predictions:
                    out["predictions"].append(
                        {"domain": domain, "bucket": b, "category": t.category,
                         "gold": t.answer, "pred": pred, "correct": bool(ok),
                         "prompt": t.prompt, "text": text}
                    )
        dom_out: Dict[str, Any] = {}
        dc = dn = 0
        for b in blist:
            n = dom_stats[b]["total"]
            c = dom_stats[b]["correct"]
            dom_out[b] = {"correct": c, "total": n, "acc": (c / n) if n else 0.0}
            dc += c
            dn += n
        dom_out["overall"] = {"correct": dc, "total": dn, "acc": (dc / dn) if dn else 0.0}
        dom_out["by_category"] = {
            k: {"correct": v[0], "total": v[1], "acc": v[0] / v[1] if v[1] else 0.0}
            for k, v in sorted(by_cat.items())
        }
        out["domains"][domain] = dom_out
        all_c += dc
        all_n += dn
    out["overall"] = {"correct": all_c, "total": all_n, "acc": (all_c / all_n) if all_n else 0.0}
    return out


def summarize_synthetic(res: Dict[str, Any]) -> Dict[str, Any]:
    """Compact copy without per-prediction text (for JSON reports)."""
    return {
        "overall": res["overall"],
        "domains": {
            d: {k: v for k, v in dd.items() if k != "by_category"}
            | {"by_category": {c: v["acc"] for c, v in dd.get("by_category", {}).items()}}
            for d, dd in res["domains"].items()
        },
    }


# --------------------------------------------------------------------- GSM8K
def load_gsm8k_test(path: str | Path, limit: int = 0) -> List[Tuple[str, str]]:
    """Load ``(question, gold_answer)`` pairs from the GSM8K test parquet."""
    from .sft import examples_from_gsm8k_pairs, load_gsm8k_pairs

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GSM8K file not found: {p}")
    pairs = load_gsm8k_pairs(p)
    exs = examples_from_gsm8k_pairs(pairs)
    out = [(e["instruction"], extract_answer(e["response"])) for e in exs]
    if limit and limit > 0:
        out = out[:limit]
    return out


def eval_gsm8k(
    model,
    tokenizer,
    examples: Sequence[Tuple[str, str]],
    max_new_tokens: int = 300,
    batch_size: int = 8,
    sampling: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    samples_per_problem: int = 1,
    seed: int = 0,
) -> Dict[str, Any]:
    """Exact-match evaluation on GSM8K-style word problems.

    ``sampling=False`` is greedy accuracy; ``sampling=True`` draws
    ``samples_per_problem`` completions per problem and reports both
    first-sample accuracy and majority-vote (self-consistency) accuracy.
    """
    from .sft import prompt_text

    prompts = [prompt_text(q, "plain") for q, _ in examples]
    golds = [g for _, g in examples]
    records: List[Dict[str, Any]] = []
    if not sampling:
        gens = generate_texts(
            model, tokenizer, prompts, max_new_tokens=max_new_tokens,
            batch_size=batch_size, temperature=0.0,
        )
        for (q, gold), p, g in zip(examples, prompts, gens):
            text = g["text"]
            pred = extract_answer(text)
            ok = numeric_match(pred, gold) or exact_match(pred, gold)
            records.append({"question": q, "gold": gold, "pred": pred, "correct": bool(ok),
                            "prompt_ids": g["prompt_ids"], "text": text[:1200]})
        acc = sum(r["correct"] for r in records) / max(1, len(records))
        return {
            "mode": "greedy", "examples": len(records), "correct": sum(r["correct"] for r in records),
            "acc": acc, "records": records,
        }

    k = max(1, int(samples_per_problem))
    expanded_prompts = [p for p in prompts for _ in range(k)]
    gens = generate_texts(
        model, tokenizer, expanded_prompts, max_new_tokens=max_new_tokens,
        batch_size=batch_size, temperature=temperature, top_p=top_p,
        top_k=50, seed=seed,
    )
    first_ok = 0
    vote_ok = 0
    for j, (q, gold) in enumerate(examples):
        samples = gens[j * k : (j + 1) * k]
        preds = []
        for g in samples:
            text = g["text"]
            pred = extract_answer(text)
            preds.append(pred)
        ok_flags = [bool(numeric_match(p, gold) or exact_match(p, gold)) for p in preds]
        # self-consistency majority vote over normalised extracted answers
        counts = Counter(normalize_answer(p) for p in preds)
        best = max(counts.values()) if counts else 0
        top = [p for p in preds if counts[normalize_answer(p)] == best]
        vote_pred = _clean_number(top[0]) if top else ""
        vote_ok_j = bool(numeric_match(vote_pred, gold) or exact_match(vote_pred, gold))
        first_ok += int(ok_flags[0])
        vote_ok += int(vote_ok_j)
        records.append({
            "question": q, "gold": gold, "preds": preds[:k], "first_pred": preds[0],
            "first_correct": ok_flags[0], "vote_pred": vote_pred, "vote_correct": vote_ok_j,
            "vote_count": best, "text": samples[0]["text"][:1200],
        })
    n = max(1, len(examples))
    return {
        "mode": "self_consistency", "examples": len(examples), "k": k,
        "temperature": temperature, "top_p": top_p,
        "first_correct": first_ok, "first_acc": first_ok / n,
        "vote_correct": vote_ok, "vote_acc": vote_ok / n,
        "records": records,
    }


# ------------------------------------------------------------ checkpoint soup
def soup_state_dicts(
    states: Sequence[Dict[str, Any]],
    weights: Optional[Sequence[float]] = None,
    use_ema: bool = True,
) -> Dict[str, Any]:
    """Average model (or EMA shadow) weights across saved checkpoints.

    Returns a full checkpoint dict (model_config from the first state, averaged
    ``model`` weights, and no optimizer state) that ``load_model`` can read.
    """
    if not states:
        raise ValueError("soup_state_dicts needs at least one state")
    if weights is None:
        weights = [1.0] * len(states)
    if len(weights) != len(states):
        raise ValueError("weights length must match states")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    ws = [float(w) / total for w in weights]
    proto = states[0]

    def _params_with_aliases(st: Dict[str, Any], params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Fill in tied aliases absent from ``params`` (e.g. EMA shadows omit ``lm_head.weight``).

        EMA shadows are built from ``named_parameters()``, which yields only one
        name per tied tensor; raw state dicts contain every alias.  Any model key
        whose tensor shares storage with a key present in ``params`` is mapped to
        that tensor so every checkpoint covers the full model key set.
        """
        out = dict(params)
        ref_model = st.get("model") or {}
        for name, ref in ref_model.items():
            if name in out:
                continue
            for other, oref in ref_model.items():
                if other not in out:
                    continue
                try:
                    same = oref.data_ptr() == ref.data_ptr() and tuple(oref.shape) == tuple(ref.shape)
                except Exception:  # noqa: BLE001
                    same = False
                if same:
                    out[name] = out[other]
                    break
        return out

    acc: Dict[str, torch.Tensor] = {}
    for st, w in zip(states, ws):
        params: Dict[str, torch.Tensor]
        if use_ema and st.get("ema"):
            ema = st["ema"]
            params = ema.get("shadow", ema)
            if not params:
                raise ValueError("checkpoint has empty EMA shadow")
        else:
            params = st["model"]
        for name, p in _params_with_aliases(st, params).items():
            if name not in acc:
                acc[name] = p.detach().to(torch.float32) * w
            else:
                acc[name] += p.detach().to(torch.float32) * w
    model_names = set(proto["model"].keys())
    if set(acc.keys()) != model_names:
        missing = sorted(model_names - set(acc.keys()))
        extra = sorted(set(acc.keys()) - model_names)
        raise ValueError(
            f"EMA shadow keys do not match model keys (missing {len(missing)}: {missing[:3]}, extra {len(extra)})"
        )
    out_model = {}
    for name, ref in proto["model"].items():
        out_model[name] = acc[name].to(dtype=ref.dtype)
    return {
        "version": 1,
        "kind": "soup",
        "step": proto.get("step", 0),
        "tokens_seen": sum(s.get("tokens_seen", 0) for s in states),
        "model_config": proto["model_config"],
        "model": out_model,
        "ema": None,
        "soup": {"sources": len(states), "weights": ws, "use_ema": bool(use_ema)},
    }


def make_soup(
    paths: Sequence[str | Path],
    weights: Optional[Sequence[float]] = None,
    use_ema: bool = True,
    out_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    states = [torch.load(Path(p), map_location="cpu", weights_only=False) for p in paths]
    soup = soup_state_dicts(states, weights=weights, use_ema=use_ema)
    soup["soup"]["paths"] = [str(p) for p in paths]
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        torch.save(soup, tmp)
        tmp.replace(out)
    return soup


# ------------------------------------------------------------ loop ablation
def eval_loop_ablation(
    model,
    tokenizer,
    bank: Dict[str, Dict[str, List[Any]]],
    loop_counts: Optional[Sequence[int]] = None,
    max_new_tokens: int = 80,
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Evaluate the same weights at several loop counts (1..cfg.n_loops)."""
    orig = int(model.cfg.n_loops)
    counts = list(loop_counts) if loop_counts is not None else list(range(1, orig + 1))
    out: Dict[str, Any] = {"loops": {}, "original_n_loops": orig}
    try:
        for k in counts:
            k = int(k)
            if k < 1 or k > orig:
                continue
            model.cfg.n_loops = k
            res = eval_synthetic(model, tokenizer, bank, max_new_tokens=max_new_tokens, batch_size=batch_size)
            out["loops"][str(k)] = summarize_synthetic(res)
    finally:
        model.cfg.n_loops = orig
    return out


# ------------------------------------------------------------ probe report
def evaluate_checkpoint(
    path: str | Path,
    tokenizer,
    device: str = "cuda",
    use_ema: bool = True,
    n_loops: Optional[int] = None,
    tasks_per_bucket: int = 24,
    max_new_tokens: int = 80,
    batch_size: int = 24,
    seed: int = EVAL_SEED,
    max_prompt_tokens: int = 180,
) -> Dict[str, Any]:
    """Load a checkpoint and compute synthetic held-out accuracies + metadata."""
    from .checkpoint import load_model

    t0 = time.time()
    model, state = load_model(path, device=device, use_ema=use_ema, n_loops=n_loops)
    bank = build_eval_bank(tokenizer, tasks_per_bucket=tasks_per_bucket, seed=seed,
                           max_prompt_tokens=max_prompt_tokens)
    res = eval_synthetic(
        model, tokenizer, bank, max_new_tokens=max_new_tokens,
        batch_size=batch_size, return_predictions=True,
    )
    samples: Dict[str, List[Dict[str, Any]]] = {}
    for p in res.get("predictions", []):
        bucket_list = samples.setdefault(p["domain"], [])
        if len(bucket_list) < 4:
            bucket_list.append(
                {k: (v[:240] if isinstance(v, str) else v) for k, v in p.items() if k != "domain"}
            )
    return {
        "path": str(path),
        "kind": state.get("kind", "pretrain"),
        "step": state.get("step"),
        "tokens_seen": state.get("tokens_seen"),
        "use_ema": bool(use_ema and state.get("ema")),
        "n_loops": int(model.cfg.n_loops),
        "params_total": int(model.num_parameters()),
        "params_active": int(model.num_active_parameters()),
        "seed": seed,
        "tasks_per_bucket": tasks_per_bucket,
        "elapsed_s": round(time.time() - t0, 2),
        "synthetic": summarize_synthetic(res),
        "samples": samples,
    }
