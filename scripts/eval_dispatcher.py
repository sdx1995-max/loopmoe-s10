"""End-to-end evaluation of the Dispatcher (core reasoning + tool/LoRA specialist).

Groups:
  A. official synthetic 360 (pure reasoning) -> must route to core (92.2%)
  B. search tools (20 held-out instructions)  -> tool model, agent mode
  C. CALC-routed logic (45 tasks: mod/bool/truth) -> tool model + calc_logic LoRA
  D. passkey retrieval (2k/4k/8k x 3 depths)   -> tool model, long-context direct

Usage: python scripts/eval_dispatcher.py --out reports_s10/eval_dispatcher.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from loopmoe.adaptive import exact_match, extract_answer, normalize_answer  # noqa: E402
from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.eval import EVAL_SEED, build_eval_bank, generate_texts  # noqa: E402
from loopmoe.longctx import load_val_docs  # noqa: E402
from loopmoe.synthetic import logic_gen  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.tools import call_tool  # noqa: E402


def extract_instr(prompt: str) -> str:
    if prompt.startswith("### Instruction:\n"):
        body = prompt[len("### Instruction:\n"):]
        return body.split("\n\n### Response:", 1)[0]
    return prompt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default=str(ROOT / "checkpoints" / "s10_ntk_contpretrain_500m_sft2" / "latest.pt"))
    ap.add_argument("--tool", default=str(ROOT / "checkpoints" / "s10_ntk_500m_tools_la_lora_v3" / "latest.pt"))
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "eval_dispatcher.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    disp = Dispatcher(core_ckpt=args.core, tool_ckpt=args.tool, device=args.device, tokenizer=tok)
    report = {}

    # ---------------- A. official synthetic 360 through routing
    bank = build_eval_bank(tok, domains=None, tasks_per_bucket=24, seed=EVAL_SEED)
    tasks = []
    for dom, bmap in bank.items():
        for b, ts in bmap.items():
            for t in ts:
                tasks.append((dom, t))
    routes = {}
    core_prompts = []
    core_tasks = []
    other = []
    for dom, t in tasks:
        instr = extract_instr(t.prompt)
        dec = route_instruction(instr, tok)
        routes[dec.reason] = routes.get(dec.reason, 0) + 1
        if dec.model_key == "core":
            core_prompts.append(t.prompt)
            core_tasks.append(t)
        else:
            other.append((dom, t, dec))
    core_model = disp._get("core")
    core_model.set_lora(None)
    ok = 0
    if core_prompts:
        gens = generate_texts(core_model, tok, core_prompts, max_new_tokens=512, batch_size=24, temperature=0.0)
        for t, g in zip(core_tasks, gens):
            if g.get("truncated") and not g.get("ids"):
                continue
            ok += int(exact_match(extract_answer(g["text"]), t.answer))
    tot = len(core_tasks) + len(other)
    for dom, t, dec in other:
        r = disp.answer(extract_instr(t.prompt), max_new_tokens=256, decision=dec)
        ok += int(exact_match(str(r["answer"]), t.answer))
    report["official_360"] = {"ok": ok, "n": tot, "acc": ok / max(1, tot), "routes": routes}
    print(f"[dispatcher] official 360: {ok}/{tot} = {ok / max(1, tot):.1%} | routes={routes}", flush=True)

    # ---------------- B. search tools (20 held-out)
    from scripts.eval_search_tools import FIXED as SEARCH_FIXED  # type: ignore
    call_ok = ans_ok = n = 0
    for group, instrs in SEARCH_FIXED.items():
        for instr in instrs:
            dec = route_instruction(instr, tok)
            r = disp.answer(instr, max_new_tokens=56, decision=dec)
            tr = r.get("trace") or {}
            tcs = tr.get("tool_calls") or []
            called = tcs[0]["tool"] if tcs else None
            n += 1
            if called != f"search_{group}":
                print(f"    CALL MISS [{group}] {instr[:55]!r} -> called={called} route={dec.reason} lora={r.get('lora_used')} tools={[(t.get('tool'), str(t.get('arg'))[:30]) for t in tcs]}", flush=True)
            if called == f"search_{group}":
                call_ok += 1
                # answer turn check via a second dispatcher call with observation context is inside Agent already
                ans = str(tr.get("answer", ""))
                obs_first = str(tcs[0].get("observation", "")).splitlines()[0] if tcs else ""
                m = re.match(r"1\.\s*\[[^\]]*\]\s*(.*?)\s+—", obs_first)
                title = m.group(1) if m else ""
                tw = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", title)][:3]
                if ans and (not tw or any(w in ans.lower() for w in tw)):
                    ans_ok += 1
    report["search_tools"] = {"tool_call_ok": call_ok, "answer_ok": ans_ok, "n": n}
    print(f"[dispatcher] search tools: tool_call {call_ok}/{n}, answer {ans_ok}/{n}", flush=True)

    # ---------------- C. CALC-routed logic (45 tasks)
    rng = random.Random(555111)
    diffs = ["easy", "medium", "hard"]
    logic = {}
    tot_ok = tot_n = 0
    for cat in ("logic_mod", "logic_bool", "logic_truth"):
        okc = 0
        ncat = 15
        for i in range(ncat):
            task = logic_gen.generate(cat, diffs[i % 3], rng)
            if cat == "logic_truth":
                gold = re.search(r"Answer:\s*([01]+)", task["response"]).group(1)
            else:
                gold = re.search(r"####\s*(-?[0-9]+)", task["response"]).group(1)
            dec = route_instruction(task["instruction"], tok)
            r = disp.answer(task["instruction"], max_new_tokens=256, decision=dec)
            pred = str(r.get("answer", ""))
            good = exact_match(pred, gold) or pred.strip() == gold.strip()
            okc += int(good)
        logic[cat] = {"ok": okc, "n": ncat}
        tot_ok += okc; tot_n += ncat
        print(f"[dispatcher] {cat}: {okc}/{ncat}", flush=True)
    report["logic_calc"] = {"cats": logic, "ok": tot_ok, "n": tot_n, "acc": tot_ok / max(1, tot_n)}
    print(f"[dispatcher] logic_calc overall: {tot_ok}/{tot_n} = {tot_ok / max(1, tot_n):.1%}", flush=True)

    # ---------------- D. passkey (9 cases)
    docs = load_val_docs(str(ROOT / "data" / "longctx" / "val.jsonl"), n=12)
    pk_ok = pk_n = 0
    for T in (2048, 4096, 8192):
        for depth in (0.1, 0.5, 0.9):
            filler = docs[(int(depth * 10) + T // 1024) % len(docs)]
            key = str(100000 + (T + int(depth * 100)) % 899999)
            n_ctx = T - 40
            n_prefix = int(n_ctx * depth)
            text_a = tok.decode(filler[:n_prefix])
            text_b = tok.decode(filler[n_prefix:n_ctx])
            sentence = f" The secret passkey is {key}. Remember this passkey. "
            instr = ("Read the text and answer the question.\n\n" + text_a + sentence + text_b
                     + "\n\nWhat is the secret passkey? Answer with the number only.")
            dec = route_instruction(instr, tok)
            r = disp.answer(instr, max_new_tokens=16, decision=dec)
            good = key in str(r.get("text", ""))
            pk_n += 1; pk_ok += int(good)
            if dec.reason != "long_context":
                print("   route mismatch:", dec.reason)
    report["passkey"] = {"ok": pk_ok, "n": pk_n, "acc": pk_ok / max(1, pk_n)}
    print(f"[dispatcher] passkey: {pk_ok}/{pk_n}", flush=True)

    # ---------------- E. RUN_PY intents (knights + multi-hop) through routing
    from loopmoe.synthetic import logic_gen as _lg
    rng_k = random.Random(919191)
    kn_ok = kn_n = kn_tools = 0
    for i in range(12):
        task = _lg.generate("logic_knights", ["easy", "medium", "hard"][i % 3], rng_k)
        gold = re.search(r"Answer:\s*(.+)$", task["response"], re.MULTILINE).group(1).strip()
        dec = route_instruction(task["instruction"], tok)
        r = disp.answer(task["instruction"], max_new_tokens=256, decision=dec)
        pred = str(r.get("answer", ""))
        tr = r.get("trace") or {}
        kn_tools += len(tr.get("tool_calls") or [])
        good = normalize_answer(pred) == normalize_answer(gold)
        kn_n += 1; kn_ok += int(good)
    report["knights_runpy"] = {"ok": kn_ok, "n": kn_n, "tool_calls": kn_tools}
    print(f"[dispatcher] knights (run_py): {kn_ok}/{kn_n} tool_calls={kn_tools}", flush=True)
    mh_ok = mh_n = 0
    for i in range(8):
        a = rng_k.randint(6, 30)
        q = f"Compute the sum of squares from 1 to {a}."
        gold = str(sum(x * x for x in range(1, a + 1)))
        dec = route_instruction(q, tok)
        r = disp.answer(q, max_new_tokens=256, decision=dec)
        good = str(r.get("answer", "")).strip() == gold
        mh_n += 1; mh_ok += int(good)
    report["multihop_runpy"] = {"ok": mh_ok, "n": mh_n}
    print(f"[dispatcher] multi-hop (run_py): {mh_ok}/{mh_n}", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
