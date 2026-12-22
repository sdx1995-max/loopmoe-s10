"""Build the download plan for F:\\knowledge from HuggingFace repos.

Caches tree listings in F:\\knowledge\\inventory.json (file lists under
``files:<repo>:<subdir>``), selects specific files per source and writes
F:\\knowledge\\plan.json with every file to download.

F: is the ONLY disk used: hard data budget ~50 GB raw + ~32 GB FTS5 index,
leaving ~35 GB free of 119.9 GB.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

HF = "https://huggingface.co"
ROOT = Path("F:/knowledge")
INV = ROOT / "inventory.json"
PLAN = ROOT / "plan.json"


def api_json(path: str, tries: int = 7):
    for t in range(tries):
        try:
            req = urllib.request.Request(HF + path, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                body = r.read().decode()
                link = r.headers.get("Link", "")
            return json.loads(body), link
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and t < tries - 1:
                time.sleep(8 + 8 * t)
                continue
            raise
        except Exception:
            if t < tries - 1:
                time.sleep(3 + 2 * t)
                continue
            raise
    raise RuntimeError("api retries exhausted")


def list_files(repo: str, subdir: str, inv: dict) -> List[Dict]:
    key = f"files:{repo}:{subdir}"
    if key in inv:
        return inv[key]
    files: List[Dict] = []
    path = f"/api/datasets/{repo}/tree/main" + (("/" + subdir) if subdir else "")
    while path:
        page, link = api_json(path)
        for e in page:
            if e.get("type") != "directory":
                files.append({"path": e["path"], "size": int(e.get("size") or 0)})
        m = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        path = m.group(1).replace(HF, "") if m else None
        if path:
            time.sleep(0.8)
    time.sleep(1.0)
    inv[key] = files
    return files


def pick_every(items: List[Dict], n: int) -> List[Dict]:
    """Pick n items evenly spread over a sorted list."""
    if n >= len(items):
        return list(items)
    if n == 1:
        return [items[0]]
    idx = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)})
    return [items[i] for i in idx]


def main() -> int:
    inv = json.loads(INV.read_text()) if INV.exists() else {}

    # (group, repo, subdir, selector fn(files)->files, out_subpath)
    specs = [
        # ---------------- wiki ----------------
        ("wiki", "wikimedia/wikipedia", "20231101.en", lambda f: f, "wikipedia_en"),
        ("wiki", "wikimedia/wikipedia", "20231101.el", lambda f: f, "wikipedia_el"),
        ("wiki", "wikimedia/wikipedia", "20231101.simple", lambda f: f, "wikipedia_simple"),
        ("wiki", "bigscience-data/roots_en_wikivoyage", "data", lambda f: f, "wikivoyage_en"),
        ("wiki", "HuggingFaceTB/cosmopedia", "data/wikihow", lambda f: f, "wikihow"),
        ("wiki", "tasksource/goal-step-wikihow", "", lambda f: [x for x in f if re.search(r"(goal|order|step)_train\.csv$", x["path"]) or x["path"].endswith(("goal/", ))][:9], "wikihow_goalstep"),
        # ---------------- code ----------------
        ("code", "bigcode/stackoverflow-clean", "data", lambda f: pick_every(sorted(f, key=lambda x: x["path"]), 30), "stackoverflow"),
        ("code", "nampdn-ai/devdocs.io", "", lambda f: [x for x in f if x["path"].endswith(".parquet")], "devdocs"),
        ("code", "bigcode/the-stack-smol", "data/markdown", lambda f: f, "the_stack_markdown"),
        ("code", "hannah-eee/arch-wiki-docs", "", lambda f: [x for x in f if x["path"].endswith(".jsonl")], "archwiki"),
        ("code", "dougiefresh/manpages", "", lambda f: [x for x in f if x["path"].endswith("train.jsonl")], "manpages"),
        # ---------------- science ----------------
        ("science", "HuggingFaceFW/fineweb-edu", "sample/10BT", lambda f: pick_every(sorted(f, key=lambda x: x["path"]), 3), "fineweb_edu"),
        ("science", "HuggingFaceTB/cosmopedia", "data/auto_math_text", lambda f: pick_every(sorted(f, key=lambda x: x["path"]), 3), "cosmopedia_math"),
        ("science", "HuggingFaceTB/cosmopedia", "data/khanacademy", lambda f: f, "cosmopedia_khan"),
        ("science", "HuggingFaceTB/cosmopedia", "data/openstax", lambda f: f, "cosmopedia_openstax"),
        ("science", "HuggingFaceTB/cosmopedia", "data/stanford", lambda f: f, "cosmopedia_stanford"),
        ("science", "common-pile/arxiv_abstracts_filtered", "", lambda f: f, "arxiv_abstracts"),
        ("science", "slinusc/PubMedAbstractsSubset", "", lambda f: pick_every(sorted([x for x in f if x["path"].endswith(".jsonl")], key=lambda x: x["path"]), 12), "pubmed_abstracts"),
        # ---------------- books ----------------
        ("books", "sedthh/gutenberg_english", "data", lambda f: f, "gutenberg"),
        ("books", "crumb/openstax-text", "data", lambda f: f, "openstax_text"),
        ("books", "HuggingFaceTB/openstax_paragraphs", "", lambda f: [x for x in f if x["path"].endswith(".jsonl")], "openstax_paragraphs"),
        ("books", "dmarx/stanford-encyclopedia-of-philosophy_dec23", "", lambda f: [x for x in f if x["path"].endswith(".jsonl")], "sep"),
        ("books", "common-pile/libretexts_filtered", "", lambda f: [x for x in f if x["path"].endswith(".gz")], "libretexts_filtered"),
        ("books", "common-pile/libretexts", "", lambda f: [x for x in f if x["path"].endswith(".gz")], "libretexts"),
        # ---------------- general_qa ----------------
        ("general_qa", "sentence-transformers/eli5", "pair", lambda f: [x for x in f if x["path"].endswith(".parquet")], "eli5"),
        ("general_qa", "lighteval/natural_questions_clean", "data", lambda f: f, "natural_questions"),
    ]
    for site in ["history", "cooking", "physics", "math", "money", "law", "english", "scifi"]:
        specs.append(("general_qa", f"mlfoundations-dev/stackexchange_{site}", "data", lambda f: f, f"stackexchange/{site}"))

    items = []
    errors = []
    for group, repo, subdir, sel, out_name in specs:
        try:
            files = list_files(repo, subdir, inv)
        except Exception as e:
            errors.append(f"{repo}/{subdir}: {e}")
            print(f"ERR {repo}/{subdir}: {e}", flush=True)
            continue
        chosen = sel(files)
        total = 0
        for x in chosen:
            rel = x["path"]
            url = f"{HF}/datasets/{repo}/resolve/main/{rel}"
            # local destination: keep relative filename under out_name
            fname = rel.split("/")[-1]
            dest = f"F:/knowledge/raw/{group}/{out_name}/{fname}"
            # avoid collisions
            items.append({"group": group, "repo": repo, "path": rel, "size": x["size"], "url": url, "dest": dest, "source": out_name})
            total += x["size"]
        print(f"{group:10s} {repo}/{subdir} -> {out_name}: {len(chosen)}/{len(files)} files, {total / 1e9:.2f} GB", flush=True)

    by_group: Dict[str, Tuple[int, float]] = {}
    for it in items:
        n, g = by_group.get(it["group"], (0, 0.0))
        by_group[it["group"]] = (n + 1, g + it["size"])
    grand = sum(s for _, s in by_group.values())
    print("\nGROUP SUMMARY")
    for g, (n, s) in by_group.items():
        print(f"  {g:12s} {n:4d} files  {s / 1e9:6.2f} GB")
    print(f"  TOTAL        {len(items):4d} files  {grand / 1e9:6.2f} GB")
    if errors:
        print("ERRORS:", errors)
    json.dump({"items": items, "total_bytes": grand, "by_group": {k: {"files": v[0], "bytes": v[1]} for k, v in by_group.items()}}, PLAN.open("w"), indent=1)
    INV.write_text(json.dumps(inv, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
