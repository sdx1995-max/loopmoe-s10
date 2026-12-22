"""Run official lm-evaluation-harness tasks for the reference HF models."""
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
from lm_eval.models.huggingface import HFLM  # noqa: E402

REPOS = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "gpt2-124m": "openai-community/gpt2",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
}
# task -> (limit, num_fewshot)
PLAN = [
    ("mmlu", 20, 5),
    ("arc_easy", 500, 0),
    ("hellaswag", 500, 0),
    ("winogrande", 500, 0),
    ("truthfulqa_mc1", 300, 0),
    ("gsm8k", 20, 0),
    ("mbpp", 10, 0),
    ("humaneval", 20, 0),
    ("ifeval", 20, 0),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="smollm2-135m,gpt2-124m,qwen2.5-0.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tasks", default=",".join(t for t, _, _ in PLAN))
    args = ap.parse_args(argv)
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    task_filter = set(args.tasks.split(","))
    for name in wanted:
        repo = REPOS[name]
        out = ROOT / "reports_s10" / f"lm_eval_{name}.json"
        report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        try:
            lm = HFLM(pretrained=repo, dtype="float16", device=args.device, batch_size=1)
        except Exception as exc:  # noqa: BLE001
            print(f"[{name}] load ERROR: {type(exc).__name__}: {exc}", flush=True)
            continue
        for task, limit, fewshot in PLAN:
            if task not in task_filter:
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
