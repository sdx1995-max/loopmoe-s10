"""Fast pre-gate (~5-7 min) for the 100M continued-pretraining checkpoint.

Compares the new checkpoint vs the original core (s10_ntk/init.pt):
  * held-out NLL on data/longctx/val.jsonl
  * micro-benchmarks: MMLU 100, ARC-Easy 100, HellaSwag 100, WinoGrande 100, GSM8K 20
  * official synthetic mini-subset (60 tasks, batched generation)

Usage: python scripts/pre_gate.py --checkpoint checkpoints/s10_ntk_contpretrain_100m/latest.pt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.eval import EVAL_SEED, build_eval_bank, generate_texts  # noqa: E402
from loopmoe.longctx import load_val_docs  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from scripts.public_bench import (LoopMoECoreModel, build_arc_easy, build_gsm8k, build_hellaswag,
                                  build_mmlu, build_winogrande, eval_benchmark)  # noqa: E402

BASE = ROOT / "checkpoints" / "s10_ntk" / "init.pt"


def nll_heldout(ckpt: str, tok, device: str = "cuda", n_docs: int = 12, seq_len: int = 512):
    docs = load_val_docs(str(ROOT / "data" / "longctx" / "val.jsonl"), n=n_docs)
    seqs = []
    for d in docs:
        if len(d) >= seq_len + 1:
            seqs.append(d[:seq_len])
    model, _ = load_model(ckpt, device=device, use_ema=True)
    model.eval()
    total = 0.0
    ntok = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for ids in seqs:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(x, return_logits=True)[0]
            loss = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum")
            total += float(loss.item())
            ntok += len(ids) - 1
    del model
    torch.cuda.empty_cache()
    return total / max(1, ntok), len(seqs)


def official_mini(ckpt: str, tok, device: str = "cuda", n: int = 60):
    model, _ = load_model(ckpt, device=device, use_ema=True)
    model.eval()
    if hasattr(model, "set_lora"):
        model.set_lora(None)
    bank = build_eval_bank(tok, domains=None, tasks_per_bucket=24, seed=EVAL_SEED)
    tasks = []
    for dom, bmap in bank.items():
        for b, ts in bmap.items():
            for t in ts:
                tasks.append(t)
    rng = random.Random(2027)
    rng.shuffle(tasks)
    tasks = tasks[:n]
    gens = generate_texts(model, tok, [t.prompt for t in tasks], max_new_tokens=512, batch_size=24, temperature=0.0)
    ok = 0
    for t, g in zip(tasks, gens):
        if g.get("truncated") and not g.get("ids"):
            continue
        ok += int(exact_match(extract_answer(g["text"]), t.answer))
    del model
    torch.cuda.empty_cache()
    return {"ok": ok, "n": len(tasks), "acc": ok / max(1, len(tasks))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "s10_ntk_contpretrain_100m" / "latest.pt"))
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "pre_gate_100m.json"))
    args = ap.parse_args(argv)
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    t0 = time.time()
    report = {"checkpoint": str(args.checkpoint), "base": str(args.base)}

    print("[pre-gate] held-out NLL...", flush=True)
    nll_base, nd = nll_heldout(args.base, tok, args.device)
    nll_new, _ = nll_heldout(args.checkpoint, tok, args.device)
    report["nll"] = {"base": round(nll_base, 4), "new": round(nll_new, 4),
                     "delta": round(nll_new - nll_base, 4), "docs": nd}
    print(f"[pre-gate] NLL base={nll_base:.4f} new={nll_new:.4f} delta={nll_new - nll_base:+.4f}", flush=True)

    builders = {"mmlu": build_mmlu, "arc_easy": build_arc_easy, "hellaswag": build_hellaswag,
                "winogrande": build_winogrande, "gsm8k": build_gsm8k}
    limits = {"mmlu": 100, "arc_easy": 100, "hellaswag": 100, "winogrande": 100, "gsm8k": 20}
    model = LoopMoECoreModel(device=args.device, ckpt=args.checkpoint)
    report["micro"] = {}
    for name, lim in limits.items():
        items = builders[name](lim)
        res = eval_benchmark(name, model, items, args.device)
        report["micro"][name] = {"ok": res["ok"], "n": res["n"], "acc": round(res["acc"], 4),
                                 "elapsed_s": res["elapsed_s"]}
        print(f"[pre-gate] {name:12s} {res['ok']}/{res['n']} = {res['acc']:.3f} ({res['elapsed_s']}s)", flush=True)
    del model
    torch.cuda.empty_cache()

    print("[pre-gate] official mini-subset (60)...", flush=True)
    report["official_mini"] = official_mini(args.checkpoint, tok, args.device, n=60)
    print(f"[pre-gate] official mini {report['official_mini']['ok']}/{report['official_mini']['n']} = "
          f"{report['official_mini']['acc']:.3f}", flush=True)

    report["baseline_ref"] = {"mmlu": 0.249, "arc_easy": 0.292, "hellaswag": 0.332, "winogrande": 0.470,
                              "gsm8k_lite": 0.035, "official": 0.922, "nll_note": "higher is worse"}
    report["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[pre-gate] wrote {args.out} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
