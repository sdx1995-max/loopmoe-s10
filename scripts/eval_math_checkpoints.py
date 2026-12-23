"""Quick math-suite evaluation of math-expert checkpoints (fresh unseen subset)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from scripts.eval_fresh_unseen import check_item  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=r"D:\loopmoe_math_experts_6h")
    ap.add_argument("--data", default=str(ROOT / "data" / "eval" / "fresh_unseen_2026-12-23.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "math_experts_checkpoint_eval.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tot", type=int, default=4)
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["category"] in ("math_word", "math_direct")]
    ckpt_dir = Path(args.ckpt_dir)
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        ckpts.append(latest)
    if not ckpts:
        print("[math-ckpt] no checkpoints found", flush=True)
        return 1
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    out_rows = []
    for ck in ckpts:
        t0 = time.time()
        disp = Dispatcher(core_ckpt=str(ck), device=args.device, tokenizer=tok, tot_samples=args.tot)
        disp._get("core")
        res = []
        for row in rows:
            dec = route_instruction(row["prompt"], tok)
            r = disp.answer(row["prompt"], max_new_tokens=256, decision=dec)
            ok, detail = check_item(row, r)
            res.append({
                "id": row["id"], "category": row["category"], "ok": bool(ok),
                "gold": row["gold"], "pred": str(r.get("answer", ""))[:200],
                "route": dec.reason, "detail": detail,
            })
        mw = [x for x in res if x["category"] == "math_word"]
        md = [x for x in res if x["category"] == "math_direct"]
        rec = {
            "checkpoint": str(ck),
            "step": int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else None,
            "math_word": sum(x["ok"] for x in mw), "math_word_n": len(mw),
            "math_direct": sum(x["ok"] for x in md), "math_direct_n": len(md),
            "total_ok": sum(x["ok"] for x in res), "total_n": len(res),
            "elapsed_s": round(time.time() - t0, 1),
            "items": res,
        }
        out_rows.append(rec)
        print(f"[math-ckpt] {ck} | math_word {rec['math_word']}/{rec['math_word_n']} "
              f"math_direct {rec['math_direct']}/{rec['math_direct_n']} "
              f"total {rec['total_ok']}/{rec['total_n']} ({rec['elapsed_s']}s)", flush=True)
        disp._models.clear()
        torch.cuda.empty_cache()
    report = {"data": args.data, "rows": out_rows}
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[math-ckpt] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
