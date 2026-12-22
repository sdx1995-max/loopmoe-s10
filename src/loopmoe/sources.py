"""Local dataset readers for everything under ``downloads/``.

Every reader yields plain text strings and is streaming (no dataset is loaded
fully into RAM).  Paths are resolved relative to the project root so scripts
can run from any working directory.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "downloads"


def _paths(pattern: str) -> List[Path]:
    return sorted(Path(p) for p in glob.glob(str(DOWNLOADS / pattern)))


def parquet_column(pattern: str, column: str, batch_size: int = 512) -> Iterator[str]:
    """Yield non-empty strings from a parquet column, streaming row groups."""
    for path in _paths(pattern):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=[column]):
            for value in batch.column(0).to_pylist():
                if value:
                    yield str(value)


def jsonl_field(pattern: str, field: str) -> Iterator[str]:
    """Yield one string field per JSONL line."""
    for path in _paths(pattern):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                v = d.get(field)
                if isinstance(v, str) and v:
                    yield v
                elif v is not None:
                    yield str(v)


def krynex_rows(pattern: str) -> Iterator[Dict[str, Any]]:
    for path in _paths(pattern):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def krynex_text(pattern: str) -> Iterator[str]:
    for d in krynex_rows(pattern):
        problem = (d.get("problem") or "").strip()
        reasoning = (d.get("reasoning") or "").strip()
        answer = str(d.get("answer") or "").strip()
        if not problem or not reasoning:
            continue
        yield f"{problem}\n\n{reasoning}\n\nAnswer: {answer}\n"


def qa_text(pattern: str) -> Iterator[str]:
    """Yield ``question + answer`` pairs from a two-column parquet."""
    for path in _paths(pattern):
        pf = pq.ParquetFile(path)
        cols = [c for c in ("question", "answer") if c in pf.schema_arrow.names]
        if len(cols) < 2:
            continue
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            questions = batch.column(0).to_pylist()
            answers = batch.column(1).to_pylist()
            for q, a in zip(questions, answers):
                if q and a:
                    yield f"{str(q).strip()}\n\n{str(a).strip()}\n"


def smoltalk_conversations(name: str) -> Iterator[List[Dict[str, str]]]:
    """Yield each row's ``messages`` list as normalized role/content dicts."""
    pattern = f"smoltalk/{name}-train.parquet"
    for path in _paths(pattern):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=128, columns=["messages"]):
            for messages in batch.column(0).to_pylist():
                if not messages:
                    continue
                msgs: List[Dict[str, str]] = []
                for m in messages:
                    if isinstance(m, dict):
                        role = str(m.get("role", "")).strip().lower()
                        content = str(m.get("content", "") or "").strip()
                        if content:
                            msgs.append({"role": role, "content": content})
                if msgs:
                    yield msgs


def smoltalk_flat(name: str) -> Iterator[str]:
    for msgs in smoltalk_conversations(name):
        parts = []
        for m in msgs:
            who = {"system": "System", "user": "User", "assistant": "Assistant"}.get(
                m["role"], m["role"].title()
            )
            parts.append(f"{who}: {m['content']}")
        yield "\n".join(parts) + "\n"


def jsonl_pair_text(pattern: str, field_a: str, field_b: str) -> Iterator[str]:
    """Yield ``### Instruction: ... ### Response: ...`` blocks from paired JSONL fields."""
    for path in _paths(pattern):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                a = str(d.get(field_a) or "").strip()
                b = str(d.get(field_b) or "").strip()
                if a and b:
                    yield f"### Instruction:\n{a}\n\n### Response:\n{b}\n"


def json_list_pair_text(pattern: str, field_a: str, field_b: str) -> Iterator[str]:
    """Yield ``### Instruction: ... ### Response: ...`` blocks from a JSON array file.

    Some HuggingFace datasets ship as a single JSON array of objects (e.g.
    MetaMathQA 395 MB, MathInstruct 212 MB).  The file is parsed once into
    memory when the stream is opened; the returned iterator then yields texts.
    """
    for path in _paths(pattern):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for d in data:
            if not isinstance(d, dict):
                continue
            a = str(d.get(field_a) or "").strip()
            b = str(d.get(field_b) or "").strip()
            if a and b:
                yield f"### Instruction:\n{a}\n\n### Response:\n{b}\n"


# ----------------------------------------------------------------------------
# Named sources.  Each key maps to a zero-arg callable returning an iterator
# of text strings.  Add new datasets here and they become available to the
# tokenizer, pretraining and SFT builders automatically.
# ----------------------------------------------------------------------------
SOURCES = {
    "tinystories": lambda: parquet_column("tinystories-gpt4-clean/*.parquet", "text"),
    "simplestories": lambda: parquet_column("simplestories/*.parquet", "story"),
    "cosmopedia": lambda: parquet_column("cosmopedia-100k/*.parquet", "text"),
    "fineweb-edu": lambda: parquet_column("fineweb-edu/*.parquet", "text"),
    "finemath": lambda: parquet_column("finemath/*.parquet", "text"),
    "gsm8k-train": lambda: qa_text("gsm8k/train.parquet"),
    "gsm8k-test": lambda: qa_text("gsm8k/test.parquet"),
    "orca-math": lambda: qa_text("orca-math/*.parquet"),
    "krynex-math-logic": lambda: krynex_text("krynex-math-logic/*.jsonl"),
    "krynex-digital-logic": lambda: krynex_text("krynex-digital-logic/*.jsonl"),
    "krynex-science": lambda: krynex_text("krynex-science/*.jsonl"),
    "krynex-cyber": lambda: krynex_text("krynex-cyber/*.jsonl"),
    "stack-smol-c": lambda: jsonl_field("the-stack-smol-xl/c/data.json", "content"),
    "stack-smol-cpp": lambda: jsonl_field("the-stack-smol-xl/cpp/data.json", "content"),
    "ajibawa-c": lambda: jsonl_field("ajibawa-c/*.jsonl", "code"),
    "ajibawa-cpp": lambda: jsonl_field("ajibawa-cpp/*.jsonl", "code"),
    "smoltalk-everyday": lambda: smoltalk_flat("everyday-conversations"),
    "smoltalk-metamathqa": lambda: smoltalk_flat("metamathqa-50k"),
    "smoltalk-openhermes": lambda: smoltalk_flat("openhermes-100k"),
    "smoltalk-selfoss": lambda: smoltalk_flat("self-oss-instruct"),
    "smoltalk-numina": lambda: smoltalk_flat("numina-cot-100k"),
    # v2 extra downloads (HuggingFace):
    "metamathqa": lambda: json_list_pair_text("metamathqa/*.json", "query", "response"),
    "mathinstruct": lambda: json_list_pair_text("mathinstruct/*.json", "instruction", "output"),
    "magicoder-oss": lambda: jsonl_pair_text("magicoder-oss/*.jsonl", "problem", "solution"),
}


def iter_source(name: str) -> Iterator[str]:
    if name not in SOURCES:
        raise KeyError(f"unknown source '{name}'; known: {sorted(SOURCES)}")
    return SOURCES[name]()


def iter_with_char_budget(texts: Iterator[str], max_chars: int) -> Iterator[str]:
    """Yield texts until ``max_chars`` characters have been emitted."""
    used = 0
    for text in texts:
        if not text:
            continue
        if used >= max_chars:
            return
        room = max_chars - used
        if len(text) > room:
            text = text[:room]
        used += len(text)
        yield text
