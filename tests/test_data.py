import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from loopmoe.data import PretrainData, ShardStream, ShardWriter, build_manifest
from loopmoe.plan import (
    INITIAL_DOMAIN_WEIGHTS,
    PRETRAIN_DOMAINS,
    iter_plan_streams,
    planned_tokens_by_domain,
)


def test_plan_totals_and_shares():
    by_domain = planned_tokens_by_domain()
    assert set(by_domain) == set(PRETRAIN_DOMAINS)
    total = sum(by_domain.values())
    assert 495_000_000 <= total <= 505_000_000
    assert abs(sum(INITIAL_DOMAIN_WEIGHTS.values()) - 1.0) < 1e-9
    # shares within each domain sum to 1 (base shares + synth_share)
    from loopmoe.plan import PRETRAIN_PLAN

    for domain, plan in PRETRAIN_PLAN.items():
        base = sum(s["share"] for s in plan["streams"].values())
        assert abs(base + plan["synth_share"] - 1.0) < 1e-9, domain
    names = [n for n, _ in iter_plan_streams()]
    assert len(names) == len(set(names))
    synth = [n for n, s in iter_plan_streams() if s["kind"] == "synth"]
    assert len(synth) == 15


def test_shard_writer_and_stream_roundtrip(tmp_path):
    w = ShardWriter(tmp_path, "toy", shard_tokens=10)
    w.write(np.arange(0, 7, dtype=np.uint16))
    w.write(np.arange(7, 25, dtype=np.uint16))
    files, total = w.close()
    assert total == 25
    assert files == ["toy-00000.bin", "toy-00001.bin", "toy-00002.bin"]
    s = ShardStream("toy", files, tmp_path)
    assert s.n_tokens == 25
    assert s.slice(0, 5).tolist() == [0, 1, 2, 3, 4]
    assert s.slice(8, 6).tolist() == [8, 9, 10, 11, 12, 13]  # crosses shard boundary
    assert s.slice(23, 2).tolist() == [23, 24]
    rng = np.random.default_rng(0)
    for _ in range(20):
        win = s.sample(7, rng)
        assert len(win) == 7
        assert np.all(np.diff(win.astype(int)) == 1)


def _make_toy_manifest(tmp_path: Path) -> Path:
    records = {}
    # domain a: 3 real streams (tokens = constant ids) + synth buckets
    for name, dom, kind, share, const in [
        ("a_real", "a", "real", 0.5, 1),
        ("b_real", "b", "real", 0.5, 2),
    ]:
        w = ShardWriter(tmp_path, name, shard_tokens=500)
        w.write(np.full(400, const, dtype=np.uint16))
        files, n = w.close()
        records[name] = {"domain": dom, "kind": kind, "files": files, "n_tokens": n, "share": share}
    for dom, base in [("a", 10), ("b", 20)]:
        for j, bucket in enumerate(["easy", "medium", "hard"]):
            name = f"synth_{dom}_{bucket}"
            w = ShardWriter(tmp_path, name, shard_tokens=500)
            w.write(np.full(300, base + j, dtype=np.uint16))
            files, n = w.close()
            records[name] = {
                "domain": dom, "kind": "synth", "bucket": bucket, "files": files, "n_tokens": n
            }
    meta = {"a": {"synth_share": 0.5}, "b": {"synth_share": 0.5}}
    manifest = build_manifest(tmp_path, records, meta, eos_id=99, pad_id=98, bos_id=97, vocab_size=100)
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    return p


def test_pretrain_data_mixture_probabilities(tmp_path):
    mp = _make_toy_manifest(tmp_path)
    data = PretrainData(mp, domain_weights={"a": 0.75, "b": 0.25})
    assert data.total_tokens() == 2 * 400 + 6 * 300
    pa = data.stream_probs("a")
    assert abs(pa["a_real"] - 0.5) < 1e-9
    assert abs(pa["synth_a_easy"] - 1.0 / 6) < 1e-9
    assert abs(sum(pa.values()) - 1.0) < 1e-9
    # adapt bucket weights: all mass to hard
    data.set_bucket_weights("a", {"easy": 0.0, "medium": 0.0, "hard": 1.0})
    pa = data.stream_probs("a")
    assert pa["synth_a_hard"] == pytest.approx(0.5)
    assert pa["synth_a_easy"] == 0.0
    assert pa["a_real"] == pytest.approx(0.5)

    rng = np.random.default_rng(0)
    batch, doms = data.sample_batch_with_domains(400, 16, rng)
    assert batch.shape == (400, 17)
    counts = Counter(doms)
    assert counts["a"] > counts["b"]
    # when domain a sampled -> either value 1 (real) or 12 (hard bucket)
    a_rows = batch[[i for i, d in enumerate(doms) if d == "a"]]
    vals = a_rows[:, 0].tolist()
    assert set(vals) <= {1, 12}
    # real rows contain constant 1s
    assert max(a_rows[0]) <= 22


def test_invalid_domain_weights_rejected(tmp_path):
    mp = _make_toy_manifest(tmp_path)
    data = PretrainData(mp)
    with pytest.raises(ValueError):
        data.set_domain_weights({"a": 0.0, "b": 0.0})
