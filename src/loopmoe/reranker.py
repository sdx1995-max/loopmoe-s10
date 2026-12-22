"""CPU cross-encoder reranker for the offline knowledge bases.

Uses ``cross-encoder/ms-marco-TinyBERT-L-2-v2`` (~17.5 MB, 4.4M params) loaded
from a local directory (default ``F:/knowledge/reranker/tinybert``), running on
CPU with no VRAM.  It re-scores the FTS5 top candidates so the two most
relevant chunks are returned to the agent.

Set ``LOOPMOE_RERANK=0`` to disable (falls back to the FTS order).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Optional

import torch

DEFAULT_DIR = Path(os.environ.get("LOOPMOE_RERANKER_DIR", "F:/knowledge/reranker/tinybert"))
_LOCK = threading.Lock()
_INSTANCE: Optional["CrossEncoderReranker"] = None
_FAILED = False


class CrossEncoderReranker:
    def __init__(self, model_dir: Optional[str | Path] = None, max_length: int = 256, threads: int = 4):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        d = str(model_dir or DEFAULT_DIR)
        self.tok = AutoTokenizer.from_pretrained(d)
        self.model = AutoModelForSequenceClassification.from_pretrained(d)
        self.model.eval()
        torch.set_num_threads(max(1, int(threads)))
        self.max_length = int(max_length)

    @torch.no_grad()
    def score(self, query: str, texts: List[str]) -> List[float]:
        if not texts:
            return []
        enc = self.tok(
            [(str(query), str(t)[:1200]) for t in texts],
            padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
        )
        logits = self.model(**enc).logits
        return [float(x) for x in logits.view(-1).tolist()]


def get_reranker() -> Optional[CrossEncoderReranker]:
    """Lazy singleton; returns None when disabled or the model is missing."""
    global _INSTANCE, _FAILED
    if os.environ.get("LOOPMOE_RERANK", "1") == "0":
        return None
    with _LOCK:
        if _INSTANCE is not None or _FAILED:
            return _INSTANCE
        try:
            _INSTANCE = CrossEncoderReranker()
        except Exception:
            _FAILED = True
            _INSTANCE = None
        return _INSTANCE
