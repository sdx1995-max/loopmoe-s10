"""Shared data plans for pretraining (and curriculum/mixture metadata).

500M-token pretraining mixture (domain shares of optimiser tokens):

    english  40%  (stories + web + synthetic stories)
    code     20%  (real C/C++ + synthetic C/C++ tasks)
    math     15%  (real math + synthetic arithmetic/word problems)
    logic    15%  (Krynex digital logic + synthetic logic puzzles)
    instruct 10%  (SmolTalk slices + synthetic instruction tasks)

Within each domain, every stream has a fixed share of the domain's tokens
except synthetic difficulty buckets, whose relative weights are adapted online
by the curriculum (frontier target accuracy 0.5-0.8).  Domain weights are also
adapted online (multiplicative EMA, floor 5%, ceiling 50%).
"""

from __future__ import annotations

PRETRAIN_TOTAL_TOKENS = 500_000_000

PRETRAIN_DOMAINS = ("english", "code", "math", "logic", "instruct")

INITIAL_DOMAIN_WEIGHTS = {
    "english": 0.40,
    "code": 0.20,
    "math": 0.15,
    "logic": 0.15,
    "instruct": 0.10,
}

# Synthetic generator domain (see loopmoe.synthetic.registry) per data domain.
SYNTH_GEN_DOMAIN = {
    "english": "story",
    "code": "code",
    "math": "math",
    "logic": "logic",
    "instruct": "instruct",
}

# Synthetic streams are generated per difficulty bucket and named
# ``synth_<gen_domain>_<bucket>``.
DIFFICULTY_BUCKETS = ("easy", "medium", "hard")

# stream name -> source name in loopmoe.sources.SOURCES
PRETRAIN_PLAN = {
    "english": {
        "synth_share": 0.05,
        "streams": {
            "tinystories": {"source": "tinystories", "tokens": 70_000_000, "share": 0.35},
            "simplestories": {"source": "simplestories", "tokens": 50_000_000, "share": 0.25},
            "cosmopedia": {"source": "cosmopedia", "tokens": 30_000_000, "share": 0.15},
            "fineweb_edu": {"source": "fineweb-edu", "tokens": 40_000_000, "share": 0.20},
        },
    },
    "code": {
        "synth_share": 0.20,
        "streams": {
            "stack_c": {"source": "stack-smol-c", "tokens": 20_000_000, "share": 0.20},
            "stack_cpp": {"source": "stack-smol-cpp", "tokens": 25_000_000, "share": 0.25},
            "ajibawa_c": {"source": "ajibawa-c", "tokens": 15_000_000, "share": 0.15},
            "ajibawa_cpp": {"source": "ajibawa-cpp", "tokens": 20_000_000, "share": 0.20},
        },
    },
    "math": {
        "synth_share": 0.24,
        "streams": {
            "finemath": {"source": "finemath", "tokens": 27_000_000, "share": 27 / 75},
            "krynex_math_logic": {"source": "krynex-math-logic", "tokens": 12_000_000, "share": 12 / 75},
            "orca_math": {"source": "orca-math", "tokens": 8_000_000, "share": 8 / 75},
            "numina": {"source": "smoltalk-numina", "tokens": 9_000_000, "share": 9 / 75},
            "gsm8k_train": {"source": "gsm8k-train", "tokens": 1_000_000, "share": 1 / 75},
        },
    },
    "logic": {
        "synth_share": 0.40,
        "streams": {
            "krynex_digital_logic": {"source": "krynex-digital-logic", "tokens": 45_000_000, "share": 0.60},
        },
    },
    "instruct": {
        "synth_share": 0.60,
        "streams": {
            "smoltalk_openhermes": {"source": "smoltalk-openhermes", "tokens": 10_000_000, "share": 0.20},
            "smoltalk_metamathqa": {"source": "smoltalk-metamathqa", "tokens": 4_500_000, "share": 0.09},
            "smoltalk_selfoss": {"source": "smoltalk-selfoss", "tokens": 4_000_000, "share": 0.08},
            "smoltalk_everyday": {"source": "smoltalk-everyday", "tokens": 500_000, "share": 0.03},
        },
    },
}


def synth_stream_name(domain: str, bucket: str) -> str:
    return f"synth_{SYNTH_GEN_DOMAIN[domain]}_{bucket}"


def iter_plan_streams(plan="v1"):
    """Yield flattened (stream_name, spec) tuples for all pretraining streams.

    Real-stream specs carry ``domain, kind='real', source, tokens, share``.
    Synthetic buckets carry ``domain, kind='synth', gen_domain, bucket, tokens``
    where ``tokens`` is an equal split of ``domain_synth_tokens``.
    """
    plan_dict = _resolve_plan(plan)
    for domain, dom_plan in plan_dict.items():
        for name, spec in dom_plan["streams"].items():
            yield name, {"domain": domain, "kind": "real", **spec}
        # Synthetic buckets split the domain's synthetic token budget evenly.
        domain_target = sum(s["tokens"] for s in dom_plan["streams"].values()) / (1.0 - dom_plan["synth_share"])
        synth_tokens = domain_target * dom_plan["synth_share"]
        per_bucket = int(round(synth_tokens / len(DIFFICULTY_BUCKETS)))
        for bucket in DIFFICULTY_BUCKETS:
            yield synth_stream_name(domain, bucket), {
                "domain": domain,
                "kind": "synth",
                "gen_domain": SYNTH_GEN_DOMAIN[domain],
                "bucket": bucket,
                "tokens": per_bucket,
            }


def planned_tokens_by_domain(plan="v1") -> dict:
    out = {d: 0 for d in PRETRAIN_DOMAINS}
    for _name, spec in iter_plan_streams(plan):
        out[spec["domain"]] += int(spec["tokens"])
    return out


def _resolve_plan(plan) -> Dict[str, dict]:
    if isinstance(plan, str):
        if plan not in PRETRAIN_PLANS:
            raise KeyError(f"unknown plan {plan!r}; known: {sorted(PRETRAIN_PLANS)}")
        return PRETRAIN_PLANS[plan]
    return plan


# ----------------------------------------------------------------------------
# v2 mixture (~1.5B planned tokens): bigger real-pool caps wherever downloads
# still have headroom (code, math, english, instruct) + three new HuggingFace
# sources (metamathqa, mathinstruct, magicoder-oss) + krynex-science/cyber +
# ~3x synthetic budget (regenerated with a new seed offset by prepare_pretrain).
# Same domain shares as v1 (40/20/15/15/10 initial, adapted online).
# ----------------------------------------------------------------------------
PRETRAIN_PLAN_V2 = {
    "english": {
        "synth_share": 30 / 469,
        "streams": {
            "tinystories": {"source": "tinystories", "tokens": 150_000_000, "share": 150 / 439},
            "simplestories": {"source": "simplestories", "tokens": 100_000_000, "share": 100 / 439},
            "cosmopedia": {"source": "cosmopedia", "tokens": 60_000_000, "share": 60 / 439},
            "fineweb_edu": {"source": "fineweb-edu", "tokens": 120_000_000, "share": 120 / 439},
            "krynex_cyber": {"source": "krynex-cyber", "tokens": 9_000_000, "share": 9 / 439},
        },
    },
    "code": {
        "synth_share": 60 / 400,
        "streams": {
            "stack_c": {"source": "stack-smol-c", "tokens": 40_000_000, "share": 40 / 340},
            "stack_cpp": {"source": "stack-smol-cpp", "tokens": 45_000_000, "share": 45 / 340},
            "ajibawa_c": {"source": "ajibawa-c", "tokens": 100_000_000, "share": 100 / 340},
            "ajibawa_cpp": {"source": "ajibawa-cpp", "tokens": 90_000_000, "share": 90 / 340},
            "magicoder_oss": {"source": "magicoder-oss", "tokens": 65_000_000, "share": 65 / 340},
        },
    },
    "math": {
        "synth_share": 0.15,
        "streams": {
            "finemath": {"source": "finemath", "tokens": 90_000_000, "share": 90 / 325},
            "krynex_math_logic": {"source": "krynex-math-logic", "tokens": 12_000_000, "share": 12 / 325},
            "orca_math": {"source": "orca-math", "tokens": 30_000_000, "share": 30 / 325},
            "numina": {"source": "smoltalk-numina", "tokens": 20_000_000, "share": 20 / 325},
            "gsm8k_train": {"source": "gsm8k-train", "tokens": 1_000_000, "share": 1 / 325},
            "metamathqa": {"source": "metamathqa", "tokens": 100_000_000, "share": 100 / 325},
            "mathinstruct": {"source": "mathinstruct", "tokens": 65_000_000, "share": 65 / 325},
            "krynex_science": {"source": "krynex-science", "tokens": 7_000_000, "share": 7 / 325},
        },
    },
    "logic": {
        "synth_share": 120 / 165,
        "streams": {
            "krynex_digital_logic": {"source": "krynex-digital-logic", "tokens": 45_000_000, "share": 1.0},
        },
    },
    "instruct": {
        "synth_share": 57 / 103.5,
        "streams": {
            "smoltalk_openhermes": {"source": "smoltalk-openhermes", "tokens": 22_000_000, "share": 22 / 46.5},
            "smoltalk_metamathqa": {"source": "smoltalk-metamathqa", "tokens": 14_000_000, "share": 14 / 46.5},
            "smoltalk_selfoss": {"source": "smoltalk-selfoss", "tokens": 10_000_000, "share": 10 / 46.5},
            "smoltalk_everyday": {"source": "smoltalk-everyday", "tokens": 500_000, "share": 0.5 / 46.5},
        },
    },
}

PRETRAIN_PLANS = {"v1": PRETRAIN_PLAN, "v2": PRETRAIN_PLAN_V2}
