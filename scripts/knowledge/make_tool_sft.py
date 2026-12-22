"""Generate SFT examples for the 5 offline search tools (search_wiki, ...).

For every scenario it emits two examples in the existing SFT format:

1. tool-call turn: instruction (+ tools block) -> ``TOOL: search_x(query)``
2. answer turn:    same instruction + ``TOOL: ...\\nOBSERVATION: <real hits>``
                   -> ``Answer: <top hit summary>``

Queries come from real corpus titles/questions (Wikipedia titles, ArchWiki
titles / manpage questions, PubMed titles, Gutenberg/SEP titles, Natural
Questions / ELI5 / StackExchange questions) and observations come from the
actual SQLite FTS5 knowledge DBs (so the model learns the real result style).

Optionally mixes in replay examples from the previous SFT set to avoid
forgetting.  Output: data/sft/search_tools_sft.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from loopmoe import knowledge as K  # noqa: E402

RAW = K.RAW_DIR

TEMPLATES = {
    "wiki": [
        "What does Wikipedia say about {q}?",
        "Look up {q} in Wikipedia.",
        "Search Wikipedia for {q}.",
        "Give me information about {q} from Wikipedia.",
        "search_wiki({q})",
    ],
    "code": [
        "Search Stack Overflow for {q}.",
        "How can I {q}? Check Stack Overflow.",
        "Look up {q} in the code knowledge base.",
        "search_code({q})",
        "Find a programming answer about {q}.",
    ],
    "science": [
        "What does science say about {q}?",
        "Find scientific research about {q}.",
        "Search the science corpus for {q}.",
        "search_science({q})",
    ],
    "books": [
        "Find books about {q}.",
        "Search the books library for {q}.",
        "Which book covers {q}? Search the books.",
        "search_books({q})",
    ],
    "general_qa": [
        "Ask the general Q&A: {q}",
        "Search general questions for {q}.",
        "What do people say about {q}? Search the Q&A.",
        "search_general_qa({q})",
    ],
}


def _clean_q(s) -> str:
    s = str(s or "").replace("\n", " ").replace("\r", " ").replace("\t", " ")
    s = re.sub(r"[\\\"<>{}|*_]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .?!:;,-")
    if len(s) > 75:
        s = s[:75].rsplit(" ", 1)[0]
    return s


def bank_wiki(rng, n=250):
    import pyarrow.parquet as pq
    out = []
    files = sorted(glob.glob(str(RAW / "wiki" / "wikipedia_simple" / "*.parquet")))
    files += sorted(glob.glob(str(RAW / "wiki" / "wikipedia_en" / "*.parquet")))[:12]
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=2048, columns=["title"]):
            for t in b.to_pydict()["title"]:
                q = _clean_q(t)
                if 3 <= len(q) <= 45 and not re.search(r"[\d()\[\]/:]", q):
                    out.append(q)
            if len(out) > 6000:
                break
        if len(out) > 6000:
            break
    rng.shuffle(out)
    return out[:n]


def bank_code(rng, n=140):
    out = []
    p = RAW / "code" / "archwiki" / "arch_wiki.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("lang") in ("en", "", None):
                q = _clean_q(r.get("title"))
                if 3 <= len(q) <= 50:
                    out.append(q)
    p = RAW / "code" / "manpages" / "train.jsonl"
    if p.exists():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if i % 7:
                continue
            try:
                r = json.loads(line)
                msgs = r.get("messages") or []
                q = _clean_q(msgs[0].get("content", "")) if msgs else ""
                q = re.sub(r"^(what|how|why|when|where|which|is|are|can|do|does)\b", lambda m: m.group(0), q)
                if 8 <= len(q) <= 75:
                    out.append(q)
            except Exception:
                continue
            if len(out) > 4000:
                break
    rng.shuffle(out)
    return out[:n]


def bank_science(rng, n=140):
    out = []
    for f in sorted(glob.glob(str(RAW / "science" / "pubmed_abstracts" / "*.jsonl")))[:4]:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i % 9:
                    continue
                try:
                    t = _clean_q(json.loads(line).get("title"))
                    if 10 <= len(t) <= 75:
                        out.append(t)
                except Exception:
                    continue
                if len(out) > 5000:
                    break
        if len(out) > 5000:
            break
    rng.shuffle(out)
    return out[:n]


def bank_books(rng, n=100):
    import pyarrow.parquet as pq
    out = []
    for f in sorted(glob.glob(str(RAW / "books" / "gutenberg" / "*.parquet")))[:6]:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=32, columns=["METADATA"]):
            for md in b.to_pydict()["METADATA"]:
                try:
                    q = _clean_q(json.loads(md).get("title"))
                    if 3 <= len(q) <= 60 and not re.search(r"[\d/:]", q):
                        out.append(q)
                except Exception:
                    continue
            if len(out) > 1500:
                break
        if len(out) > 1500:
            break
    p = RAW / "books" / "sep" / "stanford-encyclopedia-of-philosophy_dec23.jsonl"
    if p.exists():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if i % 3:
                continue
            try:
                q = _clean_q(json.loads(line).get("title"))
                if 4 <= len(q) <= 60:
                    out.append(q)
            except Exception:
                continue
    rng.shuffle(out)
    return out[:n]


def bank_general_qa(rng, n=140):
    import pyarrow.parquet as pq
    out = []
    for f in sorted(glob.glob(str(RAW / "general_qa" / "natural_questions" / "*.parquet")))[:3]:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=256, columns=["question"]):
            for q in b.to_pydict()["question"]:
                q = _clean_q(q)
                if 8 <= len(q) <= 75 and q.endswith("") and "?" not in q:
                    out.append(q)
            if len(out) > 4000:
                break
        if len(out) > 4000:
            break
    # eli5 + stackexchange questions
    for pat in ["general_qa/eli5/*.parquet", "general_qa/stackexchange/*/*.parquet"]:
        for f in sorted(glob.glob(str(RAW / pat.replace("general_qa/", "general_qa/"))))[:10]:
            try:
                pf = pq.ParquetFile(f)
                b = next(pf.iter_batches(batch_size=256, columns=["question" if "eli5" in f else "instruction"]))
                col = "question" if "eli5" in f else "instruction"
                for q in b.to_pydict()[col]:
                    q = _clean_q(q)
                    if 8 <= len(q) <= 70:
                        out.append(q)
            except Exception:
                continue
    rng.shuffle(out)
    return out[:n]


BANK_FNS = {"wiki": bank_wiki, "code": bank_code, "science": bank_science, "books": bank_books, "general_qa": bank_general_qa}


def _answer_from_obs(obs: str) -> str:
    first = obs.splitlines()[0] if obs else ""
    m = re.match(r"1\.\s*\[[^\]]*\]\s*(.*)", first)
    body = m.group(1) if m else first
    body = body.replace("[", "").replace("]", "").replace("…", "").strip()
    if " — " in body:
        title, snip = body.split(" — ", 1)
    else:
        title, snip = body, ""
    title = title.strip()[:80]
    snip = re.sub(r"\s+", " ", snip).strip()[:140].rstrip()
    if snip:
        return f"Answer: {title} — {snip}"
    return f"Answer: {title}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "search_tools_sft.jsonl"))
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--replay", type=int, default=900, help="how many old SFT examples to mix in")
    ap.add_argument("--scenarios", default="wiki:170,code:110,science:110,books:70,general_qa:100")
    ap.add_argument("--banks", default=str(ROOT / "data" / "sft" / "search_banks.json"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    counts = {}
    for part in args.scenarios.split(","):
        k, v = part.split(":")
        counts[k.strip()] = int(v)
    cached = {}
    if args.banks and Path(args.banks).exists():
        cached = json.loads(Path(args.banks).read_text(encoding="utf-8"))
    examples = []
    stats = {}
    for group, n in counts.items():
        if cached.get(group):
            bank = list(cached[group])
            rng.shuffle(bank)
        else:
            bank = [q for q in BANK_FNS[group](rng, n=n * 2) if q]
        rng.shuffle(bank)
        made = 0
        tries = 0
        qi = 0
        while made < n and qi < len(bank) and tries < n * 5:
            tries += 1
            q = bank[qi]; qi += 1
            obs = K.search_tool(group, q, k=2)
            if not obs or obs.startswith("ERROR") or obs.startswith("No results"):
                continue
            obs_short = obs if len(obs) <= 430 else obs[:430].rsplit(" ", 1)[0] + " …"
            tmpl = rng.choice(TEMPLATES[group])
            instr = tmpl.format(q=q)
            call_line = f"TOOL: search_{group}({q})"
            examples.append({
                "instruction": instr, "prompt_kind": "tools", "context": "",
                "response": call_line, "category": f"tool_search_{group}", "domain": "instruct",
                "source": "search_tool_call",
            })
            examples.append({
                "instruction": instr, "prompt_kind": "tools",
                "context": f"{call_line}\nOBSERVATION: {obs_short}",
                "response": _answer_from_obs(obs), "category": f"tool_search_{group}_answer",
                "domain": "instruct", "source": "search_tool_answer",
            })
            made += 1
        stats[group] = made
        print(f"[sft] {group}: {made} scenarios from {qi} queries tried ({tries} attempts)", flush=True)
    if args.replay:
        old = []
        p = ROOT / "data" / "sft" / "train.jsonl"
        if p.exists():
            with p.open(encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    try:
                        old.append(json.loads(line))
                    except Exception:
                        continue
        rng.shuffle(old)
        rep = old[:args.replay]
        examples.extend(rep)
        print(f"[sft] replay mixed: {len(rep)} examples from {len(old)} old SFT", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    json.dump({"scenarios": stats, "examples": len(examples), "replay": args.replay},
              (out.parent / "search_tools_sft_stats.json").open("w"), indent=1)
    print(f"[sft] wrote {len(examples)} examples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
