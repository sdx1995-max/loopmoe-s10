"""lm-eval runner for HF reference models using our own HFModel wrapper
(works around HFLM's triton import on Windows)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from lm_eval import simple_evaluate  # noqa: E402
from lm_eval.api.model import LM  # noqa: E402

from scripts.public_bench import HF_MODELS, HFModel  # noqa: E402

PLAN = [
    ("mmlu", 20, 5),
    ("arc_easy", 500, 0),
    ("hellaswag", 500, 0),
    ("winogrande", 500, 0),
    ("truthfulqa_mc1", 300, 0),
    ("gsm8k", 20, 0),
]


class HFWrapperLM(LM):
    def __init__(self, name: str, repo: str, device: str = "cuda"):
        super().__init__()
        self._device = device
        self.model = HFModel(name, repo, device=device)

    def loglikelihood(self, requests):
        return [(float(self.model.loglikelihood(*req.args)), False) for req in requests]

    def loglikelihood_rolling(self, requests):
        return [(float(self.model.loglikelihood("", req.args[0])), False) for req in requests]

    def generate_until(self, requests):
        out = []
        for req in requests:
            context, kw = req.args
            kw = kw or {}
            text = self.model.generate(context, max_new_tokens=int(kw.get("max_gen_toks", 256) or 256))
            for stop in (kw.get("until") or []):
                if stop and stop in text:
                    text = text.split(stop)[0]
            out.append(text)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="smollm2-135m,qwen2.5-0.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tasks", default=",".join(t for t, _, _ in PLAN))
    args = ap.parse_args(argv)
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    tf = set(args.tasks.split(","))
    for name in wanted:
        out = ROOT / "reports_s10" / f"lm_eval_{name}.json"
        report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        lm = HFWrapperLM(name, HF_MODELS[name], device=args.device)
        for task, limit, fewshot in PLAN:
            if task not in tf:
                continue
            t0 = time.time()
            print(f"[{name}] {task} limit={limit} fewshot={fewshot}", flush=True)
            try:
                res = simple_evaluate(model=lm, tasks=[task], num_fewshot=fewshot, limit=limit, batch_size=1,
                                      device=args.device, log_samples=False, confirm_run_unsafe_code=True,
                                      verbosity="ERROR")
                for k, v in (res.get("results", {}) if isinstance(res, dict) else {}).items():
                    report[k] = v
                    print(f"[{name}] {k}: {json.dumps(v, default=str)[:300]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                report[task] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[{name}] {task} ERROR: {type(exc).__name__}: {exc}", flush=True)
            report[f"_{task}_elapsed_s"] = round(time.time() - t0, 1)
            out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
