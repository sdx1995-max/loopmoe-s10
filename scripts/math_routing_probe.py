"""Profile expert routing on math vs non-math domains (no training).

Outputs reports_s10/math_routing_probe.json and prints the top math-lifted
expert indices.  Used to pick which routed experts to selectively train.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe.checkpoint import load_model  # noqa: E402

PROBES = {
    "math": ["mathinstruct", "finemath", "metamathqa", "orca_math", "numina"],
    "code": ["ajibawa_c", "ajibawa_cpp", "magicoder_oss"],
    "logic": ["krynex_digital_logic", "synth_logic_easy"],
    "general": ["fineweb_edu", "smoltalk_openhermes", "tinystories"],
}


def load_probe_tokens(shards: Path, manifest: dict, stream_names: list[str], n_tokens: int) -> np.ndarray:
    chunks = []
    got = 0
    streams = {}
    for dom in manifest["domains"].values():
        streams.update(dom["streams"])
    for name in stream_names:
        info = streams.get(name)
        if not info:
            continue
        for fn in info["files"]:
            p = shards / fn
            if not p.exists():
                continue
            arr = np.fromfile(p, dtype=np.uint16).astype(np.int64)
            take = min(arr.size, n_tokens - got)
            if take > 0:
                chunks.append(arr[:take])
                got += take
            if got >= n_tokens:
                break
        if got >= n_tokens:
            break
    if got < n_tokens:
        raise RuntimeError(f"only {got} tokens for probes {stream_names}")
    return np.concatenate(chunks)[:n_tokens]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "checkpoints" / "s10_ntk_contpretrain_500m_sft2" / "latest.pt"))
    ap.add_argument("--shards", default=str(ROOT / "data" / "shards" / "pretrain_v2"))
    ap.add_argument("--tokens-per-domain", type=int, default=65536)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "reports_s10" / "math_routing_probe.json"))
    args = ap.parse_args(argv)

    manifest = json.loads((Path(args.shards) / "manifest.json").read_text(encoding="utf-8"))
    model, state = load_model(args.init, device="cuda", use_ema=True)
    model.eval()
    model.set_routing_stats(True)
    E = int(model.cfg.n_experts)
    S = int(args.seq_len)
    n_seq = args.tokens_per_domain // S
    out = {"checkpoint": args.init, "seq_len": S, "n_seq_per_domain": n_seq,
           "domains": {}, "experts": []}
    per_domain_gate = {}
    per_domain_block_gate = {}
    for dom, names in PROBES.items():
        toks = load_probe_tokens(Path(args.shards), manifest, names, n_seq * S)
        x_all = torch.tensor(toks.reshape(n_seq, S), dtype=torch.long, device="cuda")
        model.reset_routing_stats()
        with torch.no_grad():
            for i in range(0, n_seq, args.batch_size):
                xb = x_all[i : i + args.batch_size]
                model(xb, return_logits=False)
        st = model.routing_stats()
        blocks = {}
        gate_avg = np.zeros(E, dtype=np.float64)
        for bname, b in st["blocks"].items():
            gs = np.array(b["gate_share"], dtype=np.float64)
            sh = np.array(b["share"], dtype=np.float64)
            gate_avg += gs / max(1, len(st["blocks"]))
            blocks[bname] = {
                "share": [round(float(v), 5) for v in sh],
                "gate_share": [round(float(v), 5) for v in gs],
                "per_loop_gate_share": {
                    lk: [round(float(v), 5) for v in lv["gate_share"]]
                    for lk, lv in b["per_loop"].items()
                },
            }
        per_domain_gate[dom] = gate_avg
        per_domain_block_gate[dom] = blocks
        # combined gate share across blocks for this domain
        out["domains"][dom] = {
            "streams": names,
            "gate_share_avg_blocks": [round(float(v), 5) for v in gate_avg],
            "blocks": blocks,
        }
        top = np.argsort(-gate_avg)[:8]
        print(f"[probe] {dom:8s} top gate experts: " + ", ".join(f"e{int(i)}={gate_avg[i]:.4f}" for i in top),
              flush=True)

    math_g = per_domain_gate["math"]
    nonmath_g = np.mean([per_domain_gate[d] for d in ("code", "logic", "general")], axis=0)
    lift = (math_g + 1e-6) / (nonmath_g + 1e-6)
    # rank by math gate share weighted with lift (robust to uniform routing)
    score = math_g * np.log1p(lift)
    # also compute gate share on math for selected experts (top-k coverage before training)
    experts = []
    for e in range(E):
        experts.append({
            "expert": e,
            "math_gate": round(float(math_g[e]), 5),
            "nonmath_gate": round(float(nonmath_g[e]), 5),
            "lift": round(float(lift[e]), 3),
            "score": round(float(score[e]), 6),
        })
    experts.sort(key=lambda r: -r["score"])
    out["experts"] = experts
    topk = int(args.topk)
    out["recommended_experts"] = [r["expert"] for r in experts[:topk]]
    out["math_gate_coverage_topk"] = round(float(sum(r["math_gate"] for r in experts[:topk])), 4)
    out["uniform_math_gate"] = round(1.0 / E, 4)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[probe] ranked experts (math gate, nonmath gate, lift, score):", flush=True)
    for r in experts[:12]:
        print(f"  e{r['expert']:2d}: math={r['math_gate']:.4f} nonmath={r['nonmath_gate']:.4f} "
              f"lift={r['lift']:.2f} score={r['score']:.4f}", flush=True)
    print(f"[probe] recommended top{topk} = {out['recommended_experts']} "
          f"(math gate coverage {out['math_gate_coverage_topk']:.3f}, uniform {1/E:.3f})", flush=True)
    print(f"[probe] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
