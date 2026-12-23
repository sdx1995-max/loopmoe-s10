"""Evaluate the adopted Dispatcher on the fresh unseen set.

Usage:
  python scripts/eval_fresh_unseen.py \
    --data data/eval/fresh_unseen_2026-12-23.jsonl \
    --out reports_s10/eval_fresh_unseen.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from loopmoe.adaptive import normalize_answer  # noqa: E402
from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402


def _has_token(text: str, token: str) -> bool:
    t = normalize_answer(token)
    if not t:
        return False
    if re.fullmatch(r"[\w ]+", t) and " " not in t:
        return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", normalize_answer(text)) is not None
    return t in normalize_answer(text)


def _numeric(text: str, gold: str) -> bool:
    clean = str(text).replace(",", "")
    g = str(gold).strip()
    try:
        float(g)
    except ValueError:
        return _has_token(text, g)
    return re.search(rf"(?<![\d.]){re.escape(g)}(?![\d.])", clean) is not None


def _roles(text: str, gold: str) -> bool:
    pat = re.compile(r"([A-Z][a-z]+)\s+is a\s+(knight|knave)", re.I)
    gold_roles = {m.group(1).lower(): m.group(2).lower() for m in pat.finditer(gold)}
    if not gold_roles:
        return normalize_answer(text) == normalize_answer(gold)
    for source in (text,):
        ok = True
        for name, role in gold_roles.items():
            matches = list(re.finditer(
                rf"\b{re.escape(name)}\b([^.;\n]{{0,40}}?)\b(knight|knave)\b", source, re.I))
            if not matches or matches[-1].group(2).lower() != role:
                ok = False
                break
        if ok:
            return True
    return False


def _sequence(text: str, accept: list[str]) -> bool:
    toks = re.findall(r"[a-z0-9]+", normalize_answer(text))
    want = [normalize_answer(a) for a in accept]
    pos = 0
    for tok in toks:
        if pos < len(want) and tok == want[pos]:
            pos += 1
    return pos == len(want)


def check_item(row: dict, r: dict) -> tuple[bool, dict]:
    chk = row.get("check") or {"type": "exact"}
    typ = chk.get("type", "exact")
    gold = str(row.get("gold", ""))
    pred = str(r.get("answer", ""))
    text = str(r.get("text", ""))
    tr = r.get("trace") or {}
    if typ == "search":
        group = chk["group"]
        tcs = tr.get("tool_calls") or []
        called = tcs[0]["tool"] if tcs else None
        call_ok = called == f"search_{group}"
        obs_first = str(tcs[0].get("observation", "")).splitlines()[0] if tcs else ""
        m = re.match(r"1\.\s*\[[^\]]*\]\s*(.*?)\s+—", obs_first)
        title = m.group(1) if m else ""
        tw = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", title)][:3]
        answer = str(tr.get("answer", ""))
        ans_ok = bool(call_ok and answer and (not tw or any(w in answer.lower() for w in tw)))
        detail = {"call_ok": call_ok, "answer_ok": ans_ok, "called": called,
                  "query": tcs[0].get("arg") if tcs else None, "answer": answer[:200]}
        return bool(call_ok and ans_ok), detail
    if typ == "passkey":
        ok = gold in text or gold in pred
        return ok, {"answer_text": text[:120]}
    if typ == "exact":
        ok = normalize_answer(pred) == normalize_answer(gold) or normalize_answer(text) == normalize_answer(gold)
        return ok, {}
    if typ == "numeric":
        ok = _numeric(pred, gold) or _numeric(text, gold)
        return ok, {}
    if typ == "contains":
        ok = _has_token(text, gold) or _has_token(pred, gold)
        return ok, {}
    if typ == "one_of":
        accepts = chk.get("accept") or [gold]
        ok = any(_has_token(text, a) or _has_token(pred, a) for a in accepts)
        return ok, {"accept": accepts}
    if typ == "sequence":
        ok = _sequence(pred, chk.get("accept") or []) or _sequence(text, chk.get("accept") or [])
        return ok, {}
    if typ == "roles":
        ok = _roles(pred or text, gold) or _roles(text, gold)
        return ok, {}
    raise ValueError(f"unknown check type {typ!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "eval" / "fresh_unseen_2026-12-23.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "eval_fresh_unseen.json"))
    ap.add_argument("--core", default=None)
    ap.add_argument("--tool", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tot", type=int, default=4)
    ap.add_argument("--start", default=None, help="optional category to start from")
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    tok = BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))
    kwargs = {"device": args.device, "tokenizer": tok, "tot_samples": args.tot}
    if args.core:
        kwargs["core_ckpt"] = args.core
    if args.tool:
        kwargs["tool_ckpt"] = args.tool
    disp = Dispatcher(**kwargs)
    if hasattr(disp, "_get"):
        disp._get("core")
        disp._get("tool")
    # keep JSON-serializable checkpoint info
    core_path = getattr(disp, "core_ckpt", None)
    tool_path = getattr(disp, "tool_ckpt", None)

    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for row in rows:
        groups.setdefault(row["category"], []).append(row)

    results = []
    summary = OrderedDict()
    t_all = time.time()
    for cat, cat_rows in groups.items():
        if args.start and cat != args.start and cat not in summary:
            # simple optional skip; ignored if not matching (kept for debugging)
            pass
        cat_res = []
        t0 = time.time()
        for row in cat_rows:
            prompt = row["prompt"]
            dec = route_instruction(prompt, tok)
            max_new = 16 if row["category"] == "passkey" else (56 if row["category"] == "search_tools" else 256)
            ti = time.time()
            try:
                r = disp.answer(prompt, max_new_tokens=max_new, decision=dec)
                err = None
            except Exception as exc:  # keep going, record error honestly
                r = {"answer": "", "text": "", "trace": {}, "lora_used": None}
                err = f"{type(exc).__name__}: {exc}"
            ok, detail = check_item(row, r)
            tr = r.get("trace") or {}
            tcs = tr.get("tool_calls") or []
            rec = {
                "id": row["id"],
                "category": cat,
                "prompt": prompt if len(prompt) < 400 else prompt[:200] + f" ... [len={len(prompt)}]",
                "gold": row["gold"],
                "pred": str(r.get("answer", ""))[:300],
                "text": str(r.get("text", ""))[:120] if row["category"] == "passkey" else None,
                "ok": bool(ok),
                "check": row.get("check", {}).get("type"),
                "detail": detail,
                "route": {"reason": dec.reason, "model": dec.model_key, "lora": dec.lora, "mode": dec.mode},
                "lora_used": r.get("lora_used"),
                "tool_calls": [{"tool": t.get("tool"), "arg": str(t.get("arg"))[:120]} for t in tcs[:4]],
                "n_tool_calls": len(tcs),
                "elapsed_s": round(time.time() - ti, 2),
                "error": err,
            }
            # For passkey avoid storing huge prompts in report
            if row["category"] == "passkey":
                rec["prompt"] = re.sub(r"\s+", " ", prompt[:120]) + f" ... [len={len(prompt)}]"
            cat_res.append(rec)
            results.append(rec)
            status = "OK " if ok else "MISS"
            short_gold = str(row["gold"])[:40]
            short_pred = re.sub(r"\s+", " ", str(rec["pred"]))[:70]
            if not ok or row["category"] in ("passkey", "search_tools"):
                print(f"  [{cat}] {status} {row['id']} gold={short_gold!r} pred={short_pred!r} "
                      f"route={dec.reason}/{dec.model_key}/{dec.lora}", flush=True)
        ok_n = sum(1 for x in cat_res if x["ok"])
        n = len(cat_res)
        route_counts = Counter(x["route"]["reason"] for x in cat_res)
        lora_counts = Counter(str(x["lora_used"]) for x in cat_res)
        summary[cat] = {
            "ok": ok_n, "n": n, "acc": ok_n / max(1, n),
            "routes": dict(route_counts), "loras": dict(lora_counts),
            "elapsed_s": round(time.time() - t0, 1),
        }
        if cat == "search_tools":
            summary[cat]["tool_call_ok"] = sum(1 for x in cat_res if x["detail"].get("call_ok"))
            summary[cat]["answer_ok"] = sum(1 for x in cat_res if x["detail"].get("answer_ok"))
        print(f"[fresh] {cat:16s} {ok_n:2d}/{n:2d} = {ok_n / max(1, n):5.1%} "
              f"routes={dict(route_counts)} loras={dict(lora_counts)} ({time.time() - t0:.1f}s)", flush=True)

    total_ok = sum(1 for x in results if x["ok"])
    total_n = len(results)
    report = {
        "suite": "fresh_unseen_2026-12-23",
        "seed": 20261223,
        "data": str(args.data),
        "core": str(core_path) if core_path else None,
        "tool": str(tool_path) if tool_path else None,
        "tot_samples": args.tot,
        "total": {"ok": total_ok, "n": total_n, "acc": total_ok / max(1, total_n)},
        "by_category": summary,
        "elapsed_s": round(time.time() - t_all, 1),
        "items": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n[fresh] TOTAL {total_ok}/{total_n} = {total_ok / max(1, total_n):.1%} "
          f"({report['elapsed_s']}s) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
