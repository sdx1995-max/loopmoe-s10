"""Tokenized unsigned-16-bit shards, manifest-driven streams and mixture sampling.

Layout (for a split such as ``pretrain``)::

    data/shards/pretrain/
        manifest.json
        <stream>-00000.bin      raw little-endian uint16 token ids
        <stream>-00001.bin
        ...

Within each stream documents are separated by the tokenizer's EOS id.  A
manifest describes every domain, its streams, per-stream base shares and the
synthetic difficulty buckets (``kind == "synth"``).  ``PretrainData`` samples
sequence windows from the mixture using the current domain weights and bucket
weights, which the trainer adapts online.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def tokenizer_path() -> Path:
    return ROOT / "data" / "tokenizer.json"


def shards_dir(split: str = "pretrain") -> Path:
    return ROOT / "data" / "shards" / split


class ShardWriter:
    """Write token ids into fixed-size uint16 ``.bin`` shards."""

    def __init__(self, out_dir: str | Path, prefix: str, shard_tokens: int = 10_000_000) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_tokens = int(shard_tokens)
        self.files: List[str] = []
        self.total = 0
        self._pending: List[np.ndarray] = []
        self._pending_len = 0
        self._fh = None
        self._cur_count = 0

    def _open(self) -> None:
        name = f"{self.prefix}-{len(self.files):05d}.bin"
        self._fh = open(self.out_dir / name, "wb")
        self.files.append(name)
        self._cur_count = 0

    def _close_current(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def write(self, ids: np.ndarray) -> None:
        arr = np.asarray(ids)
        if arr.dtype != np.uint16:
            arr = arr.astype(np.uint16)
        if arr.size == 0:
            return
        self._pending.append(arr)
        self._pending_len += int(arr.size)
        self.total += int(arr.size)
        if self._pending_len >= self.shard_tokens * 2:
            self._drain(final=False)

    def _drain(self, final: bool) -> None:
        if not self._pending:
            return
        joined = np.concatenate(self._pending) if len(self._pending) > 1 else self._pending[0]
        self._pending = []
        self._pending_len = 0
        offset = 0
        n = int(joined.size)
        while offset < n:
            if self._fh is None:
                self._open()
            room = self.shard_tokens - self._cur_count
            take = min(room, n - offset)
            joined[offset : offset + take].tofile(self._fh)
            self._cur_count += take
            offset += take
            if self._cur_count >= self.shard_tokens:
                self._close_current()

    def close(self) -> Tuple[List[str], int]:
        self._drain(final=True)
        self._close_current()
        return list(self.files), int(self.total)


class ShardStream:
    """Memory-mapped read access to one tokenized stream."""

    def __init__(self, name: str, files: Sequence[str], root: Path) -> None:
        self.name = name
        self.files = list(files)
        self._arrays = [np.memmap(root / f, dtype=np.uint16, mode="r") for f in self.files]
        self._lens = [int(a.size) for a in self._arrays]
        self._starts = np.concatenate(([0], np.cumsum(self._lens))).astype(np.int64)
        self.n_tokens = int(self._starts[-1])

    def slice(self, start: int, length: int) -> np.ndarray:
        """Return ``length`` tokens starting at global position ``start``."""
        parts: List[np.ndarray] = []
        pos = int(start)
        remaining = int(length)
        while remaining > 0:
            fi = int(np.searchsorted(self._starts, pos, side="right") - 1)
            off = pos - int(self._starts[fi])
            take = min(remaining, self._lens[fi] - off)
            parts.append(np.asarray(self._arrays[fi][off : off + take]))
            pos += take
            remaining -= take
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def sample(self, length: int, rng: np.random.Generator) -> np.ndarray:
        if self.n_tokens < length:
            # Tiny streams (mostly tests): wrap around to fill the window.
            reps = int(np.ceil(length / max(1, self.n_tokens)))
            return np.tile(self.slice(0, self.n_tokens), reps)[:length]
        start = int(rng.integers(0, self.n_tokens - length + 1))
        return self.slice(start, length)

    def tokens(self) -> np.ndarray:
        """Return the whole stream as one ndarray (use only on small streams)."""
        if not self._arrays:
            return np.empty(0, dtype=np.uint16)
        return np.concatenate([np.asarray(a) for a in self._arrays])


class PretrainData:
    """Manifest-backed mixture sampler with adaptive domain/bucket weights."""

    def __init__(
        self,
        manifest_path: str | Path,
        domain_weights: Optional[Dict[str, float]] = None,
        bucket_weights: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.manifest = manifest
        self.eos_id = int(manifest.get("eos_id", 8191))
        self.pad_id = int(manifest.get("pad_id", 8189))
        self.bos_id = int(manifest.get("bos_id", 8190))

        self.streams: Dict[str, ShardStream] = {}
        self.domains: Dict[str, dict] = {}
        for dname, dinfo in manifest["domains"].items():
            streams_meta: Dict[str, dict] = {}
            for sname, sinfo in dinfo["streams"].items():
                self.streams[sname] = ShardStream(sname, sinfo["files"], self.root)
                streams_meta[sname] = {
                    "kind": sinfo.get("kind", "real"),
                    "share": float(sinfo.get("share", 0.0)),
                    "bucket": sinfo.get("bucket"),
                }
            self.domains[dname] = {
                "synth_share": float(dinfo.get("synth_share", 0.0)),
                "streams": streams_meta,
            }

        if domain_weights is None:
            names = sorted(self.domains)
            domain_weights = {d: 1.0 / len(names) for d in names}
        self.domain_weights: Dict[str, float] = dict(domain_weights)
        for d in self.domains:
            self.domain_weights.setdefault(d, 0.0)

        self.bucket_weights: Dict[str, Dict[str, float]] = {}
        for d, info in self.domains.items():
            buckets = sorted({m["bucket"] for m in info["streams"].values() if m["kind"] == "synth"})
            if not buckets:
                continue
            user = (bucket_weights or {}).get(d, {})
            bw = {b: float(user.get(b, 1.0 / len(buckets))) for b in buckets}
            total = sum(bw.values())
            if total <= 0:
                bw = {b: 1.0 / len(buckets) for b in buckets}
            else:
                bw = {b: v / total for b, v in bw.items()}
            self.bucket_weights[d] = bw

        self._stream_probs: Dict[str, Dict[str, float]] = {}
        self._rebuild()

    # ------------------------------------------------------------------ weights
    def set_domain_weights(self, weights: Dict[str, float]) -> None:
        total = sum(max(0.0, float(w)) for w in weights.values())
        if total <= 0:
            raise ValueError("domain weights sum to zero")
        for d in self.domains:
            self.domain_weights[d] = max(0.0, float(weights.get(d, 0.0))) / total
        self._rebuild()

    def set_bucket_weights(self, domain: str, weights: Dict[str, float]) -> None:
        buckets = list(self.bucket_weights.get(domain, {}))
        if not buckets:
            return
        vals = {b: max(0.0, float(weights.get(b, 0.0))) for b in buckets}
        total = sum(vals.values())
        if total <= 0:
            vals = {b: 1.0 / len(buckets) for b in buckets}
            total = 1.0
        self.bucket_weights[domain] = {b: v / total for b, v in vals.items()}
        self._rebuild()

    def _rebuild(self) -> None:
        self._stream_probs = {}
        for d, info in self.domains.items():
            probs: Dict[str, float] = {}
            synth_share = info["synth_share"]
            synth_streams = {s: m for s, m in info["streams"].items() if m["kind"] == "synth"}
            base_streams = {s: m for s, m in info["streams"].items() if m["kind"] != "synth"}
            has_synth = bool(synth_streams)
            synth_share = info["synth_share"] if has_synth else 0.0
            # Base shares are shares of the whole domain (they sum to 1-synth_share).
            base_total = sum(m["share"] for m in base_streams.values())
            if base_total > 0:
                base_mass = min(1.0, max(0.0, 1.0 - synth_share))
                for s, m in base_streams.items():
                    probs[s] = base_mass * m["share"] / base_total
            elif not has_synth:
                for s in base_streams:
                    probs[s] = 1.0 / len(base_streams)
            if has_synth:
                bw = self.bucket_weights.get(d, {})
                # Aggregate bucket weight by bucket name across streams.
                buckets = sorted({m["bucket"] for m in synth_streams.values()})
                weights = {b: max(0.0, float(bw.get(b, 0.0))) for b in buckets}
                tot = sum(weights.values())
                if tot <= 0:
                    weights = {b: 1.0 / len(buckets) for b in buckets}
                    tot = 1.0
                for s, m in synth_streams.items():
                    probs[s] = synth_share * weights[m["bucket"]] / tot
            # Normalise (guards rounding drift).
            total = sum(probs.values())
            if total <= 0:
                raise ValueError(f"domain {d!r} has no sampleable streams")
            self._stream_probs[d] = {s: p / total for s, p in probs.items()}

    def stream_probs(self, domain: str) -> Dict[str, float]:
        return dict(self._stream_probs[domain])

    # ----------------------------------------------------------------- sampling
    def sample_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> np.ndarray:
        """Return ``[batch_size, seq_len + 1]`` int64 token ids from the mixture."""
        batch, _domains = self.sample_batch_with_domains(batch_size, seq_len, rng)
        return batch

    def sample_batch_with_domains(
        self, batch_size: int, seq_len: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, List[str]]:
        doms = sorted(self.domains)
        dprobs = np.array([max(0.0, self.domain_weights[d]) for d in doms], dtype=np.float64)
        dprobs /= dprobs.sum()
        chosen = rng.choice(len(doms), size=batch_size, p=dprobs)
        out = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        chosen_domains: List[str] = []
        for i, di in enumerate(chosen):
            d = doms[int(di)]
            chosen_domains.append(d)
            sp = self._stream_probs[d]
            names = list(sp)
            p = np.array([sp[n] for n in names], dtype=np.float64)
            p /= p.sum()
            sname = names[int(rng.choice(len(names), p=p))]
            out[i] = self.streams[sname].sample(seq_len + 1, rng)
        return out, chosen_domains

    # ------------------------------------------------------------------ stats
    def total_tokens(self) -> int:
        return sum(st.n_tokens for st in self.streams.values())

    def summary(self) -> dict:
        return {
            "domains": {
                d: {
                    "weight": round(self.domain_weights.get(d, 0.0), 5),
                    "synth_share": info["synth_share"],
                    "bucket_weights": self.bucket_weights.get(d),
                    "streams": {
                        s: {
                            "n_tokens": self.streams[s].n_tokens,
                            "kind": m["kind"],
                            "share": m["share"],
                        }
                        for s, m in info["streams"].items()
                    },
                }
                for d, info in self.domains.items()
            }
        }


def load_manifest(manifest_path: str | Path) -> dict:
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def build_manifest(
    out_dir: str | Path,
    records: Dict[str, dict],
    domain_meta: Dict[str, dict],
    eos_id: int,
    pad_id: int,
    bos_id: int,
    vocab_size: int,
) -> dict:
    """Assemble the manifest dict from per-stream records and plan metadata."""
    domains: Dict[str, dict] = {}
    for domain, meta in domain_meta.items():
        domains[domain] = {
            "synth_share": float(meta.get("synth_share", 0.0)),
            "streams": {},
        }
    for name, rec in records.items():
        d = rec["domain"]
        if d not in domains:
            domains[d] = {"synth_share": 0.0, "streams": {}}
        entry = {
            "kind": rec.get("kind", "real"),
            "files": rec["files"],
            "n_tokens": int(rec["n_tokens"]),
        }
        if entry["kind"] == "synth":
            entry["bucket"] = rec["bucket"]
        else:
            entry["share"] = float(rec["share"])
        domains[d]["streams"][name] = entry
    return {
        "version": 1,
        "eos_id": int(eos_id),
        "pad_id": int(pad_id),
        "bos_id": int(bos_id),
        "vocab_size": int(vocab_size),
        "domains": domains,
    }
