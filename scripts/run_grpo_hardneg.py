"""Hard-negative GRPO round on a new LoRA adapter ('hardneg').

Collects failures from scripts/stress_eval.py (data/hardneg/hardneg_all.jsonl),
splits train/val, then runs GRPO on a fresh rank-32 LoRA adapter added on top of
the v4 checkpoint (base weights + other adapters frozen; policy = base +
hardneg adapter).  Reward:
  +1.0  correct answer AND used a tool call (CALC/RUN_PY/search_*)
   0.0  correct without tool, or wrong with tool
  -0.5  wrong answer guessed without any tool call
Group-normalised advantages (group_size 8), KL penalty vs adapter-off reference.

Usage: python scripts/run_grpo_hardneg.py --steps 12 --group-size 8
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer  # noqa: E402
from loopmoe.agent import parse_tool_call_text  # noqa: E402
from loopmoe.checkpoint import apply_ema_shadow, read_checkpoint  # noqa: E402
from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.eval import numeric_match  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402
from loopmoe.sft import prompt_text  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402


def is_correct(pred: str, gold: str, kind: str) -> bool:
    pred = str(pred or "").strip()
    gold = str(gold or "").strip()
    if not pred:
        return False
    if kind == "numeric":
        return numeric_match(pred, gold) or exact_match(pred, gold)
    return exact_match(pred, gold)


def build_model(init_ckpt: str, adapter: str = "hardneg", rank: int = 32, device: str = "cuda"):
    st = read_checkpoint(init_ckpt, map_location="cpu")
    d = dict(st["model_config"])
    names = list(d.get("lora_names") or ())
    if adapter not in names:
        names.append(adapter)
    d.update({"lora_rank": int(rank), "lora_names": names, "lora_active": adapter})
    cfg = ModelConfig.from_dict(d)
    model = LoopMoE(cfg)
    missing, unexpected = model.load_state_dict(st["model"], strict=False)
    if unexpected or any((f".lora_a.{adapter}_" not in k and f".lora_b.{adapter}_" not in k) for k in missing):
        raise SystemExit(f"load mismatch missing={missing[:4]} unexpected={unexpected[:4]}")
    if st.get("ema"):
        apply_ema_shadow(model, st["ema"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for n, p in model.named_parameters():
        if f".lora_a.{adapter}_" in n or f".lora_b.{adapter}_" in n:
            p.requires_grad_(True)
            params.append(p)
    return model, cfg, params


def gen_ids(model, tok, prompt_ids, max_new, temperature, seed, device="cuda"):
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device); gen.manual_seed(int(seed))
    with torch.no_grad():
        out_ids, out_mask = model.generate_batch(
            ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), max_new_tokens=max_new,
            eos_id=tok.eos_id, pad_id=tok.pad_id, temperature=temperature,
            top_k=50 if temperature > 0 else None, top_p=0.95 if temperature > 0 else 1.0, generator=gen,
        )
    row, m = out_ids[0].tolist(), out_mask[0].tolist()
    res = []
    for tid, ok in zip(row, m):
        if not ok:
            break
        if tid == tok.eos_id:
            break
        res.append(int(tid))
    return res


def rollout_one(model, tok, instr, gold, kind, max_new=96, temperature=0.8, seed=0, device="cuda"):
    """One trajectory: optional tool call then final answer. Returns dict with
    segments [(prompt_ids, gen_ids)] and reward."""
    model.set_lora("hardneg")
    prompt = prompt_text(instr, "tools")
    pids = tok.encode(prompt)[:900]
    gen = gen_ids(model, tok, pids, max_new, temperature, seed, device)
    text = tok.decode(gen)
    segments = [(pids, gen)]
    used_tool = False
    parsed = parse_tool_call_text(text)
    obs = None
    if parsed is not None:
        tname, targ, raw = parsed
        obs = call_tool(tname, targ)
        used_tool = True
        ctx = f"{raw}\nOBSERVATION: {obs}"
        p2 = tok.encode(prompt_text(instr, "tools", ctx))[:900]
        g2 = gen_ids(model, tok, p2, 64, temperature, seed + 100000, device)
        final_text = tok.decode(g2)
        segments.append((p2, g2))
    else:
        final_text = text
    pred = extract_answer(final_text)
    if obs is not None and str(obs).strip().replace(".", "", 1).lstrip("-").isdigit():
        # numeric observation is authoritative (same rule as the Agent)
        if not is_correct(pred, obs, "numeric"):
            pred = str(obs).strip()
    correct = is_correct(pred, gold, kind)
    if correct and used_tool:
        reward = 1.0
    elif correct and not used_tool:
        reward = 0.0
    elif (not correct) and (not used_tool):
        reward = -0.5
    else:
        reward = 0.0
    return {"segments": segments, "reward": reward, "correct": correct, "used_tool": used_tool, "pred": pred[:60]}


@torch.no_grad()
def segment_logp(model, tok, pids, gids, device="cuda"):
    ids = (pids + gids)[:1024]
    n_p = len(pids)
    if len(ids) <= n_p:
        return 0.0, 0
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        logits, _ce, _a, _z = model(x, return_logits=True)
    lp = F.log_softmax(logits[0].float(), dim=-1)
    start = n_p - 1
    tgt = y[0, start:]
    logp = lp[start:].gather(1, tgt[:, None]).squeeze(1)
    return float(logp.sum().item()), int(logp.numel())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "s10_ntk_tools_la_lora_v4" / "latest.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "hardneg" / "hardneg_all.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints" / "s10_ntk_tools_la_lora_hardneg"))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--seed", type=int, default=3131)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    rows = []
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") in ("numeric", "exact") and r.get("gold"):
            rows.append(r)
    # dedupe by instruction
    seen = set(); uniq = []
    for r in rows:
        if r["instruction"] in seen:
            continue
        seen.add(r["instruction"]); uniq.append(r)
    rng.shuffle(uniq)
    n_val = max(4, int(len(uniq) * args.val_frac))
    val, train = uniq[:n_val], uniq[n_val:]
    print(f"[hardneg-grpo] usable hard-negatives={len(uniq)} train={len(train)} val={len(val)}", flush=True)
    model, cfg, params = build_model(args.init, "hardneg", 32, args.device)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    lf = log_path.open("a", encoding="utf-8")
    t0 = time.time()
    step_records = []

    def save_ckpt(step: int):
        rec = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "model_config": cfg.to_dict(), "ema": None, "step": step, "kind": "grpo_hardneg"}
        torch.save(rec, out_dir / "latest.pt")
        torch.save(rec, out_dir / f"step_{step:04d}.pt")

    # quick baseline on val (no hardneg adapter active)
    def eval_val():
        model.set_lora(None)
        ok = tools = 0
        for i, r in enumerate(val):
            tr = rollout_one(model, tok, r["instruction"], r["gold"], r["kind"], max_new=args.max_new,
                             temperature=0.0, seed=i, device=args.device)
            ok += int(tr["correct"]); tools += int(tr["used_tool"])
        return ok, len(val), tools

    ok0, nv, tl0 = eval_val()
    print(f"[hardneg-grpo] val baseline (adapter off): {ok0}/{nv} correct, tool_use={tl0}/{nv}", flush=True)

    for step in range(1, args.steps + 1):
        torch.cuda.empty_cache()
        batch_prompts = [rng.choice(train) for _ in range(args.prompts_per_step)]
        trajs = []
        for pi, r in enumerate(batch_prompts):
            G = args.group_size
            group = [rollout_one(model, tok, r["instruction"], r["gold"], r["kind"], max_new=args.max_new,
                                 temperature=args.temperature, seed=args.seed * 100000 + step * 1000 + pi * 50 + g,
                                 device=args.device) for g in range(G)]
            rewards = [g["reward"] for g in group]
            mean = sum(rewards) / G
            std = math.sqrt(sum((x - mean) ** 2 for x in rewards) / G)
            if std < 1e-6:
                continue
            for g in group:
                g["adv"] = (g["reward"] - mean) / (std + 1e-6)
                g["prompt"] = r["instruction"]
                trajs.append(g)
        if not trajs:
            print(f"[hardneg-grpo] step {step}: all groups constant reward, skipped", flush=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss_acc = kl_acc = 0.0
        n_used = 0
        for g in trajs:
            adv = g["adv"]
            if abs(adv) < 1e-8:
                continue
            # reference logp (adapter off, no grad)
            model.set_lora(None)
            ref_sum = 0.0; ntok = 0
            for pids, gids in g["segments"]:
                lr_, nt = segment_logp(model, tok, pids, gids, args.device)
                ref_sum += lr_; ntok += nt
            if ntok == 0:
                continue
            # policy logp (hardneg active, with grad)
            model.set_lora("hardneg")
            pol_sum = 0.0
            for pids, gids in g["segments"]:
                ids = (pids + gids)[:1024]
                n_p = len(pids)
                if len(ids) <= n_p:
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=args.device)
                y = torch.tensor([ids[1:]], dtype=torch.long, device=args.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                    logits, _ce, _a, _z = model(x, return_logits=True)
                lp = F.log_softmax(logits[0].float(), dim=-1)
                start = n_p - 1
                tgt = y[0, start:]
                seg = lp[start:].gather(1, tgt[:, None]).squeeze(1)
                pol_sum = pol_sum + seg.sum()
            mean_pol = pol_sum / ntok
            mean_ref = torch.tensor(ref_sum / ntok, device=args.device)
            loss = -adv * mean_pol + args.kl_beta * (mean_pol - mean_ref)
            (loss / max(1, len(trajs))).backward()
            loss_acc += float(loss.detach()); kl_acc += float((mean_pol - mean_ref).detach()); n_used += 1
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        mean_rew = sum(g["reward"] for g in trajs) / len(trajs)
        tool_rate = sum(1 for g in trajs if g["used_tool"]) / len(trajs)
        correct_rate = sum(1 for g in trajs if g["correct"]) / len(trajs)
        rec = {"step": step, "trajs": len(trajs), "used": n_used, "mean_reward": round(mean_rew, 4),
               "tool_rate": round(tool_rate, 3), "correct_rate": round(correct_rate, 3),
               "loss": round(loss_acc / max(1, n_used), 4), "kl": round(kl_acc / max(1, n_used), 5),
               "grad_norm": round(float(gn), 4), "elapsed_s": round(time.time() - t0, 1)}
        lf.write(json.dumps(rec) + "\n"); lf.flush()
        print(f"[hardneg-grpo] step {step}/{args.steps} trajs={len(trajs)} rew={mean_rew:.3f} tool={tool_rate:.2f} "
              f"correct={correct_rate:.2f} loss={rec['loss']:.4f} kl={rec['kl']:.4f} gn={rec['grad_norm']:.3f} t={rec['elapsed_s']:.0f}s", flush=True)
        step_records.append(rec)
    save_ckpt(args.steps)
    ok1, nv, tl1 = eval_val()
    model.set_lora("hardneg")
    ok2 = tools2 = 0
    for i, r in enumerate(val):
        tr = rollout_one(model, tok, r["instruction"], r["gold"], r["kind"], max_new=args.max_new,
                         temperature=0.0, seed=i, device=args.device)
        ok2 += int(tr["correct"]); tools2 += int(tr["used_tool"])
    print(f"[hardneg-grpo] val: baseline {ok0}/{nv} (tools {tl0}) -> after GRPO (hardneg active) {ok2}/{nv} (tools {tools2})", flush=True)
    summary = {"init": args.init, "train_n": len(train), "val_n": len(val), "steps": step_records,
               "val_before": {"ok": ok0, "n": nv, "tool_use": tl0},
               "val_after": {"ok": ok2, "n": nv, "tool_use": tools2},
               "config": vars(args), "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    lf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
