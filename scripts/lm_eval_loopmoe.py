"""Run the official lm-evaluation-harness tasks against LoopMoE s10 core.

Uses lm_eval.simple_evaluate with a custom LM wrapper around our from-scratch
model. Prompts are wrapped with our plain template (### Instruction / ### Response),
matching the local public_bench.py harness.

Usage:
  python scripts/lm_eval_loopmoe.py --tasks arc_easy,hellaswag,winogrande,truthfulqa_mc1,gsm8k
  python scripts/lm_eval_loopmoe.py --tasks mmlu --mmlu-limit 20 --limit 500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from lm_eval.api.model import LM  # noqa: E402

from scripts.public_bench import LoopMoECoreModel  # noqa: E402

DEFAULT_LIMITS = {"mmlu": 20, "arc_easy": 500, "hellaswag": 500, "winogrande": 500,
                  "truthfulqa_mc1": 300, "gsm8k": 50, "mbpp": 30, "humaneval": 50, "ifeval": 50}


class LoopMoELM(LM):
    def __init__(self, device: str = "cuda", ckpt: str | None = None):
        super().__init__()
        self._device = device
        self.model = LoopMoECoreModel(device=device, ckpt=ckpt)

    def loglikelihood(self, requests):
        out = []
        for req in requests:
            context, continuation = req.args
            out.append((float(self.model.loglikelihood(context, continuation)), False))
        return out

    def loglikelihood_rolling(self, requests):
        out = []
        for req in requests:
            text = req.args[0]
            out.append((float(self.model.loglikelihood("", text)), False))
        return out

    def generate_until(self, requests):
        out = []
        for req in requests:
            context, gen_kwargs = req.args
            kw = gen_kwargs or {}
            max_new = int(kw.get("max_gen_toks", 256) or 256)
            text = self.model.generate(context, max_new_tokens=max_new)
            for stop in (kw.get("until") or []):
                if stop and stop in text:
                    text = text.split(stop)[0]
            out.append(text)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="arc_easy,hellaswag,winogrande,truthfulqa_mc1,gsm8k,mbpp,humaneval,ifeval,mmlu")
    ap.add_argument("--limit", type=int, default=None, help="override per-task limit")
    ap.add_argument("--mmlu-limit", type=int, default=None)
    ap.add_argument("--gsm8k-limit", type=int, default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "lm_eval_loopmoe.json"))
    args = ap.parse_args(argv)
    from lm_eval import simple_evaluate

    lm = LoopMoELM(device=args.device, ckpt=args.checkpoint)
    out_path = Path(args.out)
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        limit = args.limit if args.limit is not None else DEFAULT_LIMITS.get(task, 100)
        if task == "mmlu" and args.mmlu_limit is not None:
            limit = args.mmlu_limit
        if task == "gsm8k" and args.gsm8k_limit is not None:
            limit = args.gsm8k_limit
        fewshot = 5 if task == "mmlu" else 0
        t0 = time.time()
        print(f"[lm_eval] task={task} limit={limit} fewshot={fewshot}", flush=True)
        try:
            res = simple_evaluate(model=lm, tasks=[task], num_fewshot=fewshot, limit=limit, batch_size=1,
                                  device=args.device, log_samples=False, confirm_run_unsafe_code=True,
                                  verbosity="ERROR")
            results = res.get("results", {}) if isinstance(res, dict) else {}
            for k, v in results.items():
                report[k] = v
                print(f"[lm_eval] {k}: {json.dumps(v, default=str)[:400]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            report[task] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[lm_eval] {task} ERROR: {type(exc).__name__}: {exc}", flush=True)
        report[f"_{task}_elapsed_s"] = round(time.time() - t0, 1)
        out_path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print("wrote", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
