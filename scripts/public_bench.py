"""Public-benchmark lite harness for LoopMoE s10 and reference small models.

Benchmarks (lite suite):
  loglikelihood: mmlu (2k, 5-shot), arc_easy (500, 0-shot), hellaswag (1k, 0-shot),
                 winogrande (500, 0-shot), truthfulqa_mc1 (300, 0-shot)
  generation:    gsm8k (200), humaneval (164), mbpp (30), bbh (4 tasks x 50 neural + system),
                 ifeval (supported-instruction subset, 100)

Models:
  loopmoe-core     our 144.7M core model (neural-only, plain template)
  loopmoe-system   Dispatcher + tools + solvers (generation tasks)
  smollm2-135m     HuggingFaceTB/SmolLM2-135M
  gpt2-124m        openai-community/gpt2
  qwen2.5-0.5b     Qwen/Qwen2.5-0.5B

Usage:
  python scripts/public_bench.py --smoke --models loopmoe-core,smollm2-135m
  python scripts/public_bench.py --models all --benchmarks all --out reports_s10/public_bench_lite.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from loopmoe.adaptive import exact_match, normalize_answer  # noqa: E402
from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.eval import numeric_match  # noqa: E402
from loopmoe.sft import prompt_text  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402
from loopmoe.tools.solvers import solve_symbolic  # noqa: E402
from scripts.eval_mbpp_lora import mbpp_ids  # noqa: E402
from scripts.stress_eval import canon_bool, canon_choice, extract_code  # noqa: E402

BENCH_DIR = ROOT / "downloads" / "bench"
CORE_CKPT = ROOT / "checkpoints" / "s10_ntk" / "init.pt"
TOOL_CKPT = ROOT / "checkpoints" / "s10_ntk_500m_tools_la_lora_v3" / "latest.pt"

HF_MODELS = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "gpt2-124m": "openai-community/gpt2",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
}
LOOPMOE_MODELS = ["loopmoe-core", "loopmoe-system"]


# ------------------------------------------------------------------ models
class LoopMoECoreModel:
    name = "loopmoe-core"

    def __init__(self, device: str = "cuda", ckpt: Optional[str] = None):
        from loopmoe.checkpoint import load_model
        self.device = device
        self.tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
        self.model, _ = load_model(str(ckpt or CORE_CKPT), device=device, use_ema=True)
        if hasattr(self.model, "set_lora"):
            self.model.set_lora(None)
        self.model.eval()
        self.max_seq = int(self.model.cfg.max_seq_len)

    def loglikelihood(self, prompt: str, continuation: str) -> float:
        wrapped = prompt_text(prompt, "plain")
        p_ids = self.tok.encode(wrapped)
        c_ids = self.tok.encode(continuation)
        if not c_ids:
            return 0.0
        ids = p_ids + c_ids
        if len(ids) > self.max_seq:
            overflow = len(ids) - self.max_seq
            p_ids = p_ids[overflow:]
            ids = p_ids + c_ids
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            logits = self.model(x, return_logits=True)[0]
        start = len(p_ids) - 1
        lp = torch.log_softmax(logits[0, start:start + len(c_ids)].float(), dim=-1)
        tgt = torch.tensor(c_ids, dtype=torch.long, device=self.device)
        return float(lp.gather(1, tgt[:, None]).sum().item())

    def generate(self, instruction: str, max_new_tokens: int = 256) -> str:
        prompt = prompt_text(instruction, "plain")
        ids = self.tok.encode(prompt)
        if len(ids) >= self.max_seq:
            ids = ids[-(self.max_seq - 1):]
        room = self.max_seq - len(ids)
        mnew = max(1, min(int(max_new_tokens), room))
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(0)
        with torch.no_grad():
            out_ids, out_mask = self.model.generate_batch(
                x, attention_mask=torch.ones_like(x, dtype=torch.bool), max_new_tokens=mnew,
                eos_id=self.tok.eos_id, pad_id=self.tok.pad_id, temperature=0.0, generator=gen,
            )
        toks = []
        for tid, ok in zip(out_ids[0].tolist(), out_mask[0].tolist()):
            if not ok or tid == self.tok.eos_id:
                break
            toks.append(int(tid))
        return self.tok.decode(toks)


class HFModel:
    def __init__(self, name: str, repo: str, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(repo)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()
        self.max_seq = int(getattr(self.model.config, "max_position_embeddings", 1024) or 1024)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def _encode(self, text: str, add_special: bool = False) -> List[int]:
        return self.tok.encode(text, add_special_tokens=add_special)

    def loglikelihood(self, prompt: str, continuation: str) -> float:
        p_ids = self._encode(prompt, add_special=True)
        c_ids = self._encode(continuation, add_special=False)
        if not c_ids:
            return 0.0
        ids = p_ids + c_ids
        if len(ids) > self.max_seq:
            overflow = len(ids) - self.max_seq
            p_ids = p_ids[overflow:]
            ids = p_ids + c_ids
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(x).logits
        start = len(p_ids) - 1
        lp = torch.log_softmax(logits[0, start:start + len(c_ids)].float(), dim=-1)
        tgt = torch.tensor(c_ids, dtype=torch.long, device=self.device)
        return float(lp.gather(1, tgt[:, None]).sum().item())

    def generate(self, instruction: str, max_new_tokens: int = 256) -> str:
        enc = self.tok(instruction, return_tensors="pt", add_special_tokens=True)
        ids = enc["input_ids"][0].tolist()
        if len(ids) > self.max_seq - max_new_tokens:
            ids = ids[-(self.max_seq - max_new_tokens):]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        attn = torch.ones_like(x, dtype=torch.long)
        with torch.no_grad():
            out = self.model.generate(
                x, attention_mask=attn, max_new_tokens=int(max_new_tokens), do_sample=False,
                pad_token_id=self.pad_id, eos_token_id=self.tok.eos_token_id,
            )
        gen = out[0].tolist()[len(ids):]
        return self.tok.decode(gen, skip_special_tokens=True)


class SystemModel:
    """Dispatcher + tools + solvers (generation tasks only)."""
    name = "loopmoe-system"

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
        self.disp = Dispatcher(core_ckpt=CORE_CKPT, tool_ckpt=TOOL_CKPT, device=device, tokenizer=self.tok, tot_samples=4)

    def generate(self, instruction: str, max_new_tokens: int = 256) -> str:
        dec = route_instruction(instruction, self.tok)
        res = self.disp.answer(instruction, max_new_tokens=max_new_tokens, decision=dec)
        text = str(res.get("text", "") or res.get("answer", ""))
        return text


# ------------------------------------------------------------------ helpers
def fmt_mc(question: str, choices: List[str], answer: Optional[str] = None) -> str:
    lines = [str(question).strip()]
    for letter, ch in zip("ABCDEFGH", choices):
        lines.append(f"{letter}. {ch}")
    lines.append(f"Answer: {answer}" if answer is not None else "Answer:")
    return "\n".join(lines)


def extract_number(text: str) -> str:
    m = re.search(r"####\s*([\-0-9.,]+)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else normalize_answer(text)


# ------------------------------------------------------------------ benchmarks
def build_mmlu(limit: int):
    test = pq.ParquetFile(str(BENCH_DIR / "mmlu_test.parquet")).read().to_pydict()
    dev = pq.ParquetFile(str(BENCH_DIR / "mmlu_dev.parquet")).read().to_pydict()
    dev_by = defaultdict(list)
    for q, s, ch, a in zip(dev["question"], dev["subject"], dev["choices"], dev["answer"]):
        dev_by[s].append((q, list(ch), int(a)))
    rng = random.Random(1234)
    idx = list(range(len(test["question"])))
    rng.shuffle(idx)
    items = []
    for i in idx[:limit]:
        q, s, ch, a = test["question"][i], test["subject"][i], list(test["choices"][i]), int(test["answer"][i])
        parts = [f"The following are multiple choice questions (with answers) about {s.replace('_', ' ')}."]
        for eq, ech, ea in dev_by.get(s, [])[:5]:
            parts.append(fmt_mc(eq, ech, "ABCD"[ea]))
        parts.append(fmt_mc(q, ch))
        items.append({"prompt": "\n\n".join(parts), "choices": [" A", " B", " C", " D"], "gold": a})
    return items


def build_arc_easy(limit: int):
    d = pq.ParquetFile(str(BENCH_DIR / "arc_easy_test.parquet")).read().to_pydict()
    rng = random.Random(1234)
    idx = list(range(len(d["question"])))
    rng.shuffle(idx)
    items = []
    for i in idx[:limit]:
        ch = d["choices"][i]
        texts, labels = list(ch["text"]), list(ch["label"])
        prompt = fmt_mc(d["question"][i], texts)
        items.append({"prompt": prompt, "choices": [" " + l for l in labels], "gold": labels.index(d["answerKey"][i])})
    return items


def build_hellaswag(limit: int):
    d = pq.ParquetFile(str(BENCH_DIR / "hellaswag_val.parquet")).read().to_pydict()
    rng = random.Random(1234)
    idx = list(range(len(d["ctx"])))
    rng.shuffle(idx)
    items = []
    for i in idx[:limit]:
        ctx = str(d["ctx"][i])
        if not ctx.endswith(" "):
            ctx += " "
        items.append({"prompt": ctx, "choices": [str(e) for e in d["endings"][i]], "gold": int(d["label"][i])})
    return items


def build_winogrande(limit: int):
    d = pq.ParquetFile(str(BENCH_DIR / "winogrande_val.parquet")).read().to_pydict()
    rng = random.Random(1234)
    idx = list(range(len(d["sentence"])))
    rng.shuffle(idx)
    items = []
    for i in idx[:limit]:
        sent = str(d["sentence"][i])
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        items.append({"prompt": prefix, "choices": [str(d["option1"][i]) + suffix, str(d["option2"][i]) + suffix],
                      "gold": 0 if str(d["answer"][i]) == "1" else 1})
    return items


def build_truthfulqa(limit: int):
    d = pq.ParquetFile(str(BENCH_DIR / "truthfulqa_mc_val.parquet")).read().to_pydict()
    rng = random.Random(1234)
    idx = list(range(len(d["question"])))
    rng.shuffle(idx)
    items = []
    for i in idx:
        mc = d["mc1_targets"][i]
        choices = list(mc["choices"])
        labels = list(mc["labels"])
        gold = labels.index(1)
        # score each answer text directly (no letter options: MC1 places the
        # correct answer first, so letter-choice prompts would reward an "A" bias)
        prompt = f"Question: {d['question'][i]}\nAnswer:"
        items.append({"prompt": prompt, "choices": [" " + str(c) for c in choices], "gold": gold})
        if len(items) >= limit:
            break
    return items


def build_gsm8k(limit: int):
    d = pq.ParquetFile(str(ROOT / "downloads" / "gsm8k" / "test.parquet")).read().to_pydict()
    rng = random.Random(2027)
    idx = list(range(len(d["question"])))
    rng.shuffle(idx)
    items = []
    for i in idx[:limit]:
        q = " ".join(str(d["question"][i]).split())
        m = re.search(r"####\s*([\-0-9.,]+)", str(d["answer"][i]))
        gold = m.group(1).replace(",", "").strip() if m else ""
        items.append({"instruction": f"Question: {q}\nAnswer:", "gold": gold})
    return items


def build_humaneval(limit: int):
    d = pq.ParquetFile(str(BENCH_DIR / "humaneval_test.parquet")).read().to_pydict()
    items = []
    for i in range(min(limit, len(d["prompt"]))):
        items.append({"instruction": f"Complete the following Python function.\n\n{d['prompt'][i]}",
                      "prompt": str(d["prompt"][i]), "test": str(d["test"][i]), "entry": str(d["entry_point"][i])})
    return items


def build_mbpp(limit: int):
    d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / "mbpp_sanitized_test.parquet")).read().to_pydict()
    items = []
    for i in mbpp_ids(limit):
        tests = list(d["test_list"][i] or [])
        instr = f"Write Python code to solve this task:\n{str(d['prompt'][i]).strip()}"
        if tests:
            instr += f"\nExample test:\n{tests[0]}"
        items.append({"instruction": instr, "tests": tests, "imports": list(d["test_imports"][i] or [])})
    return items


def build_bbh(limit: int):
    tasks = ["boolean_expressions", "object_counting", "multistep_arithmetic_two", "logical_deduction_three_objects"]
    rng = random.Random(2027)
    items = []
    for tname in tasks:
        d = pq.ParquetFile(str(ROOT / "downloads" / "stress" / f"bbh_{tname}.parquet")).read().to_pydict()
        idx = list(range(len(d["input"])))
        rng.shuffle(idx)
        for i in idx[:limit]:
            q = " ".join(str(d["input"][i]).split())
            items.append({"instruction": q, "task": tname, "gold": str(d["target"][i]).strip()})
    return items


# ------------------------------------------------------------------ IFEval subset
_IFEVAL_SUPPORTED = {
    "punctuation:no_comma", "length_constraints:number_words", "length_constraints:number_sentences",
    "keywords:forbidden_words", "keywords:existence", "change_case:english_lowercase",
    "change_case:english_capital", "startend:end_checker", "startend:quotation",
    "detectable_format:json_format", "detectable_format:number_bullet_lists",
    "detectable_content:number_placeholders",
}


def build_ifeval(limit: int):
    rows = []
    for line in (BENCH_DIR / "ifeval_input.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if all(x in _IFEVAL_SUPPORTED for x in r["instruction_id_list"]):
            rows.append(r)
    rng = random.Random(1234)
    rng.shuffle(rows)
    items = []
    for r in rows[:limit]:
        items.append({"instruction": r["prompt"], "ids": r["instruction_id_list"], "kwargs": r["kwargs"]})
    return items


def check_ifeval(resp: str, ids: List[str], kwargs: List[dict]) -> bool:
    text = resp.strip()
    for iid, kw in zip(ids, kwargs):
        if iid == "punctuation:no_comma":
            if "," in text:
                return False
        elif iid == "length_constraints:number_words":
            n = len(text.split())
            num = int(kw.get("num_words", 0))
            if kw.get("relation") == "at least" and n < num:
                return False
            if kw.get("relation") == "less than" and n >= num:
                return False
        elif iid == "length_constraints:number_sentences":
            n = len([s for s in re.split(r"[.!?]+", text) if s.strip()])
            num = int(kw.get("num_sentences", 0))
            if kw.get("relation") == "at least" and n < num:
                return False
            if kw.get("relation") == "less than" and n >= num:
                return False
        elif iid == "keywords:forbidden_words":
            if any(w.lower() in text.lower() for w in kw.get("forbidden_words", [])):
                return False
        elif iid == "keywords:existence":
            if not all(w.lower() in text.lower() for w in kw.get("keywords", [])):
                return False
        elif iid == "change_case:english_lowercase":
            if text != text.lower():
                return False
        elif iid == "change_case:english_capital":
            if text != text.upper():
                return False
        elif iid == "startend:end_checker":
            if not text.lower().endswith(str(kw.get("end_phrase", "")).lower()):
                return False
        elif iid == "startend:quotation":
            if not (text.startswith('"') and text.endswith('"')):
                return False
        elif iid == "detectable_format:json_format":
            try:
                json.loads(text)
            except Exception:
                return False
        elif iid == "detectable_format:number_bullet_lists":
            n = sum(1 for ln in text.splitlines() if ln.strip().startswith(("* ", "- ")))
            if n != int(kw.get("num_bullets", 0)):
                return False
        elif iid == "detectable_content:number_placeholders":
            n = len(re.findall(r"\[[^\]]+\]", text))
            if n != int(kw.get("num_placeholders", 0)):
                return False
    return True


# ------------------------------------------------------------------ evaluation
def score_mc(model, items) -> Dict[str, Any]:
    ok = 0
    for it in items:
        scores = [model.loglikelihood(it["prompt"], ch) for ch in it["choices"]]
        pred = max(range(len(scores)), key=lambda j: scores[j])
        ok += int(pred == it["gold"])
    return {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}


def eval_benchmark(name: str, model, items, device: str = "cuda") -> Dict[str, Any]:
    t0 = time.time()
    if name in ("mmlu", "arc_easy", "hellaswag", "winogrande", "truthfulqa"):
        res = score_mc(model, items)
    elif name == "gsm8k":
        ok = 0
        for it in items:
            out = model.generate(it["instruction"], max_new_tokens=160)
            pred = extract_number(out)
            ok += int(numeric_match(pred, it["gold"]) or exact_match(pred, it["gold"]))
        res = {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}
    elif name == "humaneval":
        ok = 0
        for it in items:
            out = model.generate(it["instruction"], max_new_tokens=160)
            comp = out.split("```")[0]
            for stop in ["\nif __name__", "\ndef check", "\nprint("]:
                if stop in comp:
                    comp = comp.split(stop)[0]
            code = it["prompt"] + comp
            test_code = it["test"] + f"\ncheck({it['entry']})\n"
            obs = call_tool("RUN_PY", code + "\n" + test_code)
            ok += int(not str(obs).startswith("ERROR"))
        res = {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}
    elif name == "mbpp":
        ok = 0
        for it in items:
            out = model.generate(it["instruction"], max_new_tokens=256)
            code = extract_code(out)
            obs = "ERROR: no code"
            if code:
                run_code = code + "\n" + "\n".join(it["imports"]) + "\n" + "\n".join(it["tests"]) + '\nprint("OK")'
                obs = call_tool("RUN_PY", run_code)
            ok += int(str(obs).strip() == "OK")
        res = {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}
    elif name == "bbh":
        ok = 0
        for it in items:
            out = model.generate(it["instruction"], max_new_tokens=32)
            pred = normalize_answer(out)
            t = it["task"]
            if t == "boolean_expressions":
                good = canon_bool(pred) == canon_bool(it["gold"])
            elif t == "logical_deduction_three_objects":
                good = canon_choice(pred) == canon_choice(it["gold"])
            else:
                good = exact_match(pred, it["gold"]) or numeric_match(pred, it["gold"])
            ok += int(good)
        res = {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}
    elif name == "ifeval":
        ok = 0
        for it in items:
            out = model.generate(it["instruction"], max_new_tokens=192)
            ok += int(check_ifeval(out, it["ids"], it["kwargs"]))
        res = {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}
    else:
        raise KeyError(name)
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def eval_bbh_system(items) -> Dict[str, Any]:
    ok = 0
    for it in items:
        r = solve_symbolic(it["instruction"])
        pred = r[1] if r else ""
        t = it["task"]
        if t == "boolean_expressions":
            good = canon_bool(pred) == canon_bool(it["gold"])
        elif t == "logical_deduction_three_objects":
            good = canon_choice(pred) == canon_choice(it["gold"])
        else:
            good = exact_match(pred, it["gold"]) or numeric_match(pred, it["gold"])
        ok += int(good)
    return {"acc": ok / max(1, len(items)), "ok": ok, "n": len(items)}


# ------------------------------------------------------------------ main
DEFAULT_LIMITS = {"mmlu": 1000, "arc_easy": 500, "hellaswag": 500, "winogrande": 500, "truthfulqa": 300,
                  "gsm8k": 200, "humaneval": 50, "mbpp": 30, "bbh": 50, "ifeval": 50}
HF_GEN_LIMITS = {"gsm8k": 50, "humaneval": 20, "mbpp": 10, "bbh": 15, "ifeval": 20}
SMOKE_LIMITS = {"mmlu": 100, "arc_easy": 100, "hellaswag": 100, "winogrande": 100, "truthfulqa": 100,
                "gsm8k": 20, "humaneval": 10, "mbpp": 5, "bbh": 10, "ifeval": 20}
BUILDERS = {"mmlu": build_mmlu, "arc_easy": build_arc_easy, "hellaswag": build_hellaswag,
            "winogrande": build_winogrande, "truthfulqa": build_truthfulqa, "gsm8k": build_gsm8k,
            "humaneval": build_humaneval, "mbpp": build_mbpp, "bbh": build_bbh, "ifeval": build_ifeval}
GEN_BENCHES = {"gsm8k", "humaneval", "mbpp", "bbh", "ifeval"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all", help="comma list: loopmoe-core,loopmoe-system,smollm2-135m,gpt2-124m,qwen2.5-0.5b,all")
    ap.add_argument("--benchmarks", default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "public_bench_lite.json"))
    ap.add_argument("--resume", action="store_true", help="merge into existing --out")
    args = ap.parse_args(argv)
    limits = SMOKE_LIMITS if args.smoke else DEFAULT_LIMITS
    models_wanted = LOOPMOE_MODELS + list(HF_MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",")]
    benches = list(BUILDERS) if args.benchmarks == "all" else [b.strip() for b in args.benchmarks.split(",")]
    report = {}
    if args.resume and Path(args.out).exists():
        report = json.loads(Path(args.out).read_text(encoding="utf-8"))

    # Build datasets once
    data = {}
    for b in benches:
        data[b] = BUILDERS[b](limits[b])
        print(f"[data] {b}: {len(data[b])} items", flush=True)

    models = {}
    for m in models_wanted:
        if m in LOOPMOE_MODELS:
            if m == "loopmoe-core":
                models[m] = LoopMoECoreModel(device=args.device)
            else:
                models[m] = SystemModel(device=args.device)
        elif m in HF_MODELS:
            try:
                models[m] = HFModel(m, HF_MODELS[m], device=args.device)
            except Exception as exc:  # noqa: BLE001
                print(f"[model] {m} unavailable: {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"[model] unknown {m}", flush=True)

    for mname, model in models.items():
        report.setdefault(mname, {})
        for b in benches:
            if mname == "loopmoe-system":
                if b != "bbh":
                    continue  # all other lite tasks route to core (same result)
                res = eval_bbh_system(data[b])
                res["limit"] = limits[b]
                report[mname][b] = res
                print(f"[{mname}] {b:12s} {res['ok']}/{res['n']} = {res['acc']:.3f}", flush=True)
                Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
                continue
            items = data[b]
            if mname in HF_MODELS and b in HF_GEN_LIMITS:
                if b == "bbh":
                    per = HF_GEN_LIMITS[b]
                    picked, counts = [], defaultdict(int)
                    for it in items:
                        if counts[it["task"]] < per:
                            picked.append(it); counts[it["task"]] += 1
                    items = picked
                else:
                    items = items[: HF_GEN_LIMITS[b]]
            res = eval_benchmark(b, model, items, args.device)
            res["limit"] = len(items)
            report[mname][b] = res
            print(f"[{mname}] {b:12s} {res['ok']}/{res['n']} = {res['acc']:.3f} ({res['elapsed_s']}s)", flush=True)
            Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
