"""From-scratch byte-level BPE tokenizer for LoopMoE.

Design goals
------------
* Fully from scratch (no ``tokenizers`` / ``transformers`` / pretrained vocab).
* 256 byte base tokens + learned merges up to ``vocab_size`` (default 8192).
* Digits are always single tokens (pre-tokenizer never groups digits), which
  the arithmetic experiments (Lee et al., ICLR 2024) show is important.
* Punctuation / operator runs are pre-tokenized as chunks, so common C/C++
  operators (``->``, ``==``, ``<<``, ``#include`` pieces, ``####``) can become
  single tokens through merges, while words learn normal subword units.
* Control tokens live *above* the BPE vocab and are never produced by merges.

The BPE trainer uses incremental pair counts + a lazy max-heap, so training on
a ~10-30 MB sample takes seconds to a couple of minutes in pure Python.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Pre-tokenizer.  Order matters (leftmost alternative wins).
#   1. ASCII word (letters/underscore, optional single leading space,
#      optional English contraction such as don't / it's).
#   2. Unicode word (non-ASCII letters, optional single leading space).
#   3. Single digit (guarantees digit-by-digit tokens).
#   4. Run of spaces / tabs (indentation stays efficient via merges).
#   5. Newline (CRLF or LF).
#   6. Run of punctuation / operator characters.
#   7. Any other single character.
PRETOKEN_PATTERN = (
    r" ?[A-Za-z_]+(?:'[A-Za-z]+)?"
    r"| ?[^\W\d_A-Za-z]+"
    r"|[0-9]"
    r"|[ \t]+"
    r"|\r?\n"
    r"|[^\w\s]+"
    r"|[\s\S]"
)
_COMPILED_PATTERN = re.compile(PRETOKEN_PATTERN)

DEFAULT_SPECIAL_TOKENS: Tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>")


class BPETokenizer:
    """Byte-level BPE tokenizer trained from scratch."""

    def __init__(
        self,
        merges: Sequence[Sequence[int]],
        vocab_size: int = 8192,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        pattern: str = PRETOKEN_PATTERN,
        cache_size: int = 200_000,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.special_tokens = list(special_tokens)
        self.pattern = pattern
        self._regex = re.compile(pattern)
        self._cache_size = int(cache_size)
        self._cache: Dict[bytes, Tuple[int, ...]] = {}

        merges = [tuple(int(x) for x in m) for m in merges]
        if len(merges) != self.vocab_size - 256:
            raise ValueError(
                f"expected {self.vocab_size - 256} merges for vocab {self.vocab_size}, got {len(merges)}"
            )
        self.merges: List[Tuple[int, int]] = merges

        # Reconstruct byte representation of every regular token.
        token_bytes: List[bytes] = [bytes([i]) for i in range(256)]
        for a, b in merges:
            if a >= len(token_bytes) or b >= len(token_bytes):
                raise ValueError("merge references a token that does not exist yet")
            token_bytes.append(token_bytes[a] + token_bytes[b])
        self.token_bytes: List[bytes] = token_bytes

        # merge pair -> (rank, new_token_id)
        self._ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, (a, b) in enumerate(merges):
            self._ranks[(a, b)] = (rank, 256 + rank)

        # Control tokens above the BPE vocab.
        self.special_to_id: Dict[str, int] = {
            tok: self.vocab_size + i for i, tok in enumerate(self.special_tokens)
        }
        self.id_to_special: Dict[int, str] = {
            i: tok for tok, i in self.special_to_id.items()
        }
        self.pad_id: Optional[int] = self.special_to_id.get("<|pad|>")
        self.bos_id: Optional[int] = self.special_to_id.get("<|bos|>")
        self.eos_id: Optional[int] = self.special_to_id.get("<|eos|>")

    # ------------------------------------------------------------------ props
    @property
    def total_vocab_size(self) -> int:
        return self.vocab_size + len(self.special_tokens)

    def __len__(self) -> int:
        return self.total_vocab_size

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> Tuple[int, ...]:
        data = chunk.encode("utf-8")
        cached = self._cache.get(data)
        if cached is not None:
            return cached
        ids: List[int] = list(data)  # base byte tokens
        ranks = self._ranks
        while len(ids) >= 2:
            best_rank = None
            best_pos = -1
            best_new = -1
            prev = ids[0]
            for i in range(1, len(ids)):
                cur = ids[i]
                r = ranks.get((prev, cur))
                if r is not None and (best_rank is None or r[0] < best_rank):
                    best_rank = r[0]
                    best_pos = i - 1
                    best_new = r[1]
                prev = cur
            if best_rank is None:
                break
            # Merge the lowest-rank adjacent pair (leftmost wins ties, as all
            # ranks are unique the tie case is impossible anyway).
            ids[best_pos : best_pos + 2] = [best_new]
        out = tuple(ids)
        if len(self._cache) >= self._cache_size:
            # Cheap bounded cache: drop half when full.
            self._cache.clear()
        self._cache[data] = out
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encode plain text.  Special-token strings in *text* are NOT parsed."""
        ids: List[int] = []
        for m in self._regex.finditer(text):
            chunk = m.group(0)
            if len(chunk) == 1:
                # Single ASCII char -> single byte token, fast path.
                b = chunk.encode("utf-8")
                if len(b) == 1:
                    ids.append(b[0])
                    continue
            ids.extend(self._encode_chunk(chunk))
        if add_bos and self.bos_id is not None:
            ids.insert(0, self.bos_id)
        if add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def encode_special(self, token: str) -> int:
        return self.special_to_id[token]

    # ----------------------------------------------------------------- decode
    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        parts: List[bytes] = []
        n_reg = self.vocab_size
        tb = self.token_bytes
        for i in ids:
            i = int(i)
            if i < n_reg:
                parts.append(tb[i])
            else:
                sp = self.id_to_special.get(i)
                if sp is not None and not skip_special:
                    parts.append(sp.encode("utf-8"))
                elif sp is None:
                    raise ValueError(f"unknown token id {i}")
        return b"".join(parts).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "vocab_size": self.vocab_size,
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            merges=d["merges"],
            vocab_size=d["vocab_size"],
            special_tokens=d.get("special_tokens", DEFAULT_SPECIAL_TOKENS),
            pattern=d.get("pattern", PRETOKEN_PATTERN),
        )

    # --------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        max_chars: Optional[int] = 30_000_000,
        min_pair_count: int = 2,
        pattern: str = PRETOKEN_PATTERN,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Train BPE from an iterable of texts.

        Parameters
        ----------
        texts:
            Iterable of documents.  Only up to ``max_chars`` characters are
            consumed (``None`` = all).
        max_chars:
            Sampling budget.  A mixture across domains (stories, code, math,
            logic, web) is recommended so merges serve every domain.
        min_pair_count:
            Stop early if the most frequent pair is rarer than this.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        regex = re.compile(pattern)
        chunk_counts: Counter[bytes] = Counter()
        total = 0
        for text in texts:
            if not text:
                continue
            if max_chars is not None:
                remaining = max_chars - total
                if remaining <= 0:
                    break
                if len(text) > remaining:
                    text = text[:remaining]
            total += len(text)
            for m in regex.finditer(text):
                chunk = m.group(0)
                chunk_counts[chunk.encode("utf-8")] += 1
            if verbose and total // 5_000_000 != (total - len(text)) // 5_000_000:
                print(f"[bpe] consumed {total / 1e6:.1f}M chars, {len(chunk_counts)} unique chunks")

        return cls.train_from_chunk_counts(
            chunk_counts,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            min_pair_count=min_pair_count,
            pattern=pattern,
            verbose=verbose,
        )

    @classmethod
    def train_from_chunk_counts(
        cls,
        chunk_counts: Counter,
        vocab_size: int = 8192,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        min_pair_count: int = 2,
        pattern: str = PRETOKEN_PATTERN,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Core incremental BPE trainer on pre-tokenized byte chunks."""
        # Aggregate identical byte sequences (unicode chunks may produce same bytes).
        agg: Counter[bytes] = Counter()
        for chunk, c in chunk_counts.items():
            b = chunk if isinstance(chunk, (bytes, bytearray)) else chunk.encode("utf-8")
            agg[bytes(b)] += int(c)

        words: List[List[int]] = []
        freqs: List[int] = []
        for b, f in agg.items():
            if len(b) >= 2 and f > 0:
                words.append(list(b))
                freqs.append(f)

        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_words: Dict[Tuple[int, int], set] = defaultdict(set)
        for idx, seq in enumerate(words):
            f = freqs[idx]
            local: Counter = Counter()
            prev = seq[0]
            for cur in seq[1:]:
                local[(prev, cur)] += 1
                prev = cur
            for p, c in local.items():
                pair_counts[p] += c * f
                pair_words[p].add(idx)

        heap: List[Tuple[int, Tuple[int, int]]] = [(-c, p) for p, c in pair_counts.items() if c > 0]
        heapq.heapify(heap)

        merges: List[Tuple[int, int]] = []
        num_merges = vocab_size - 256
        while len(merges) < num_merges:
            best = None
            while heap:
                negc, p = heapq.heappop(heap)
                cur = pair_counts.get(p, 0)
                if cur == -negc and cur > 0:
                    best = (cur, p)
                    break
            if best is None:
                break
            count, (a, b) = best
            if count < min_pair_count:
                break
            new_id = 256 + len(merges)
            affected = list(pair_words.pop((a, b), ()))
            pair_counts[(a, b)] = 0
            for idx in affected:
                seq = words[idx]
                f = freqs[idx]
                old_local: Counter = Counter()
                prev = seq[0]
                for cur in seq[1:]:
                    old_local[(prev, cur)] += 1
                    prev = cur

                new_seq: List[int] = []
                i = 0
                n = len(seq)
                changed = False
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                        changed = True
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if not changed:
                    continue
                new_local: Counter = Counter()
                prev = new_seq[0]
                for cur in new_seq[1:]:
                    new_local[(prev, cur)] += 1
                    prev = cur

                keys = set(old_local) | set(new_local)
                for p in keys:
                    delta = new_local.get(p, 0) - old_local.get(p, 0)
                    if delta == 0:
                        continue
                    nc = pair_counts.get(p, 0) + delta * f
                    pair_counts[p] = nc
                    if new_local.get(p, 0) > 0:
                        pair_words[p].add(idx)
                    else:
                        pair_words[p].discard(idx)
                    if nc > 0:
                        heapq.heappush(heap, (-nc, p))
                words[idx] = new_seq
            merges.append((a, b))
            if verbose and (len(merges) % 1000 == 0 or len(merges) == num_merges):
                print(f"[bpe] merge {len(merges)}/{num_merges}: {a}+{b} (count {count})")

        if len(merges) < num_merges:
            if verbose:
                print(f"[bpe] corpus exhausted at {len(merges)} merges (wanted {num_merges}); padding check will fail")
            raise RuntimeError(
                f"only learned {len(merges)} merges, need {num_merges}; feed more text or lower vocab_size"
            )
        return cls(
            merges=merges,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            pattern=pattern,
        )
