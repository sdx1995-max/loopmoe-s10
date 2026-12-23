# LoopMoE s10 — Detailed benchmarks & ablations

All numbers were measured locally on an RTX 3070 Ti (8 GB VRAM, 32 GB RAM) with fixed
seeds/task sets. Raw reports live in `reports_s10/` (JSON + logs).

> **Two stacks.** Sections 1–4 document the **v1.0 legacy stack** (core `s10_ntk/init.pt`,
> tool `s10_ntk_tools_la_lora_v3/latest.pt`). The **current adopted stack** is the 500m
> continued-pretraining stack below (2026-12-23).

---

## 0. Adopted stack — 500m continued pretraining (2026-12-23)

### Continued pretraining + SFT replay

| Stage | Tokens / steps | Time | Official 360 | Held-out NLL |
|---|---|---|---|---|
| Legacy core (`s10_ntk/init.pt`) | — | — | 332/360 = 92.22% | 5.587 |
| +100M continued pretraining (`s10_ntk_contpretrain_100m`) | 100.01M / 12,208 | 272.0 min | — | 3.915 (pre-gate) |
| +290M continued pretraining (`s10_ntk_contpretrain_500m`) | 290.00M / 35,401 | 582.9 min | 325/360 = 90.28% | 3.814 |
| SFT replay 1 (`recovery_mix.jsonl`, 16k replay, lr 5e-5) | 2.64M / 999 | 14.9 min | 330/360 = 91.67% | 4.224 |
| **SFT replay 2 (targeted mix, lr 2e-5) → adopted core** | 1.36M / 374 | 7.4 min | **338/360 = 93.89%** | 4.324 |

The continued-pretraining data manifest `pretrain_v2` has 1.48B tokens across 38 streams
(english/code/math/logic/instruct); runs used grad checkpointing, seq 1024, micro-batch 4,
grad-accum 2, lr 1e-4, no-mixture/no-curriculum, warm-started from `s10_ntk/init.pt`.
SFT replay 2 mix (`data/sft/recovery_mix2.jsonl`, 6,000 examples): `code_output` 2,500,
`logic_truth` 1,500, `logic_mod` 800, `logic_gcd` 500, `math_sub` 400, `story_qa` 300.

Pre-SFT 500m base lm-eval (official harness, `reports_s10/lm_eval_loopmoe_500m.json`):
MMLU 24.65% (1140, 5-shot), ARC-Easy 30.8%/33.0% norm (500), HellaSwag 34.2%/36.8% norm (500),
WinoGrande 48.0% (500), TruthfulQA MC1 26.33% (300), GSM8K 200 strict 2.0% / flexible 3.5%.
Micro-eval of the final SFT2 core (`post_gate_500m_sft2.json`): MMLU 28/100, ARC-Easy 22/100,
HellaSwag 26/100, WinoGrande 53/100, GSM8K 0/20, official mini 58/60 = 96.7%.

### Rebuilt tool stack (same 4 recipes on the new base)

| Step | Checkpoint | Recipe | Time |
|---|---|---|---|
| 1. Search-tools SFT | `s10_ntk_500m_tools/latest.pt` | frozen experts, 252 steps / 2 epochs, lr 1.5e-4 | 2.1 min |
| 2. Gated passkey adapter | `s10_ntk_500m_tools_la/step_0300.pt` | rank 16, 98,304 params, 300 steps, lr 5e-4 | 7.4 min |
| 3. LoRA `calc_logic` | `s10_ntk_500m_tools_la_lora32/latest.pt` | rank 32, 366 steps, lr 7e-4 | 3.1 min |
| 4. LoRA `run_py_multihop` v3 | `s10_ntk_500m_tools_la_lora_v3/latest.pt` | rank 32, 540 steps, lr 7e-4 | 4.7 min |

### Regression gates — adopted vs legacy

| Gate | Legacy v1.0 | **Adopted 500m stack** |
|---|---|---|
| Official 360 (Dispatcher) | 334/360 = 92.8% | **343/360 = 95.3%** (routes: 332 pure, 25 logic, 3 code_execution) |
| Official 360 (core alone) | 332/360 = 92.2% | **338/360 = 93.9%** |
| Search tools standalone (20) | 20/20 calls, 18/20 answers | **19/20 calls & 19/20 answers** |
| Search tools in Dispatcher (20) | 18/20 calls, 15/20 answers | **17/20 calls, 16/20 answers** |
| Passkey 2k–8k standalone | 36/36 = 100% | **32/36 = 88.9%** |
| Passkey in Dispatcher (9) | 9/9 | **9/9** |
| CALC logic (45) | 82.2% greedy / 86.7% ToT=4 | **43/45 = 95.6%** (greedy & ToT=4; mod 15/15, bool 13/15, truth 15/15) |
| RUN_PY standalone (30) | 29/30 = 96.7% | **30/30 = 100%** (knights 12/12, py_output 10/10, error recovery 8/8) |
| RUN_PY in Dispatcher | knights 12/12, multi-hop 8/8 | knights 12/12, multi-hop 7/8 |

Note: the adopted dispatcher routes 3 `logic_knights` tasks in the official bank to
tool + `run_py_multihop` (`code_execution`). Release checkpoints
(`checkpoints/release_v1.1/core_500m_sft2.pt`, `tool_500m_v3.pt`, attached to GitHub release
v1.1) are weights-only copies with the EMA shadow baked in; `verify_release_ckpt.py` confirms
bit-identical logits (0.0 diff) and the release core re-ran official 360 at 338/360 = 93.89%
(`reports_s10/eval_official_release_core.json`).

---

## 1. Legacy v1.0 — Dispatcher end-to-end (`eval_dispatcher.json`)

| Suite | Result |
|---|---|
| Official synthetic 360 | **334/360 = 92.8%** (335 pure → core, 25 logic → tool + calc_logic) |
| Passkey 2k / 4k / 8k × depths | **9/9 = 100%** (long-context route → tool + gated passkey adapter) |
| CALC logic (mod / bool / truth, 45 tasks) | **37/45 = 82.2%** (greedy) |
| Search tools (full agent loop, 20 held-out) | tool_call **18/20**, answer **15/20** (standalone: 20/20 calls & 18/20 answers) |
| RUN_PY intents (knights + multi-hop) | knights 12/12, multi-hop 8/8 (rechecked `eval_runpy` 29/30) |

Note: after the knights rule was added to the Dispatcher, 3 `logic_knights` tasks in the
official synthetic bank route to tool + `run_py_multihop` instead of core.

---

## 2. Legacy v1.0 — CALC logic LoRA (`eval_logic_calc.py`, 45 held-out tasks)

| Metric | base `step_0300` | + LoRA `calc_logic` |
|---|---|---|
| logic_mod (agent) | 8/15 | **15/15 = 100%** |
| logic_bool (agent) | 12/15 | 11/15 = 73% |
| logic_truth (agent) | 3/15 | 11/15 = 73% |
| **CALC logic overall** | **23/45 = 51.1%** | **37/45 = 82.2%** |
| Search tools (tool_call) | 20/20 | 20/20 ✓ |
| Passkey (2k–8k, 2 trials) | 36/36 | 18/18 ✓ |
| Official @512 (LoRA active) | 87.8% | 85.0% (LoRA acts everywhere; the Dispatcher sends pure tasks to core) |

**Tree-of-Thoughts (ToT=4, temp 0.7, execution-verified majority vote):**

| Category | Greedy | ToT=4 |
|---|---|---|
| logic_mod | 15/15 | 15/15 |
| logic_bool | 11/15 | 11/15 |
| logic_truth | 11/15 | **13/15** |
| **Overall** | 37/45 = 82.2% | **39/45 = 86.7%** |

Recheck after restoring the training-time `TOOLS_BLOCK`: 38/45 = 84.4%.

---

## 3. Legacy v1.0 — RUN_PY agent eval (`eval_runpy.py`, 30 held-out tasks)

| Task (agent mode, 30 held-out) | baseline (LoRA none) | + LoRA run_py v1 | v2 (2-arg helper) | **v3 (single-string `solve_knights(text)`)** |
|---|---|---|---|---|
| logic_knights | 4/12 (33%) | 4/12 (33%) — no gain (template solver errors) | 3/12 | **12/12 = 100%** |
| py_output | 0/10 | **10/10 = 100%** | 10/10 | **10/10 = 100%** |
| error_recovery (2–3 hops after ERROR) | 0/8 | 6/8 = 75% (16 tool calls — retries work) | 1/8 | **7/8 = 88%** (multi-hop) |
| **Overall** | **4/30 = 13.3%** | **20/30 = 66.7%** | 14/30 | **29/30 = 96.7%** |

- v1 used the old template (2-arg helper); v2 used the 2-argument `solve_knights(names, rules)`
  and failed on copied statements; v3 accepts a single string `solve_knights(text)` and parses
  `X says: "..."` statements directly.
- **Prompt sensitivity:** adding NOTE/workspace tools to `sft.TOOLS_BLOCK` degraded v3 knights
  from 12/12 to 3/12; restoring the original training-time `TOOLS_BLOCK` brought it back to
  12/12 and recheck confirmed 29/30 = 96.7%.

---

## 4. Legacy v1.0 — Other suites

| Suite | Result | Notes |
|---|---|---|
| BBH boolean_expressions | 250/250 = 100% | deterministic symbolic solver |
| BBH multistep_arithmetic_two | 250/250 = 100% | deterministic symbolic solver |
| BBH logical_deduction_three_objects | 250/250 = 100% | deterministic symbolic solver |
| BBH object_counting | 250/250 = 100% | deterministic symbolic solver |
| Long-context passkey 2k–8k | 36/36 = 100% | tool base + gated long adapter |
| Long-context NLL (held-out) | 5.49 @ 8k / 5.62 @ 16k | flat vs short context |
| Search tools + TinyBERT reranker | 19/20 top-1 | 22,393,495 docs / 49.69 GB |
| GSM8K test subset (200) | 15/200 = 7.5% | 144M model limit |
| MBPP sanitized test (30) | 0/30 | 144M model limit (standard prompt incl. example test) |
| Stress subset combined (130) | 64/130 = 49.2% | GSM8K 4/40, BBH 60/60 (solvers), MBPP 0/30 |

---

## 5. Report map (`reports_s10/`)

| Report | Contents |
|---|---|
| `eval_dispatcher_new.json` | **adopted 500m stack**: official 360 routing, search tools, CALC logic, passkey, runpy intents |
| `eval_official_500m_sft2.json`, `eval_official_500m_sft.json`, `eval_official_500m.json` | official 360 for SFT2 (adopted), SFT1 and pre-SFT 500m base |
| `post_gate_500m*.json`, `pre_gate_100m.json` | held-out NLL + micro benchmarks (MMLU/ARC/Hella/Wino/GSM8K + official mini) |
| `lm_eval_loopmoe_500m.json` | official lm-eval on the pre-SFT 500m base (MMLU/ARC/Hella/Wino/TruthfulQA/GSM8K) |
| `eval_search_tools_new.json`, `passkey_new.json`, `eval_logic_tot4_new.json`, `eval_runpy_new.json` | **adopted 500m stack** standalone gates |
| `cont_pretrain_100m_gc.log`, `cont_pretrain_500m.log`, `sft_recovery_500m.log`, `sft_recovery2_500m.log`, `rebuild_tools_*.log` | continued-pretraining, SFT replay and tool-stack rebuild logs |
| `eval_dispatcher.json` | legacy v1.0 Dispatcher report |
| `eval_logic_tot4.json`, `eval_logic_tot4_recheck.json` | CALC logic greedy/ToT |
| `eval_runpy_v3.json`, `eval_runpy_v3_recheck.json` | RUN_PY knights/py_output/error recovery |
| `eval_search_tools_*.json` | standalone search tools with/without reranker |
| `stress_before.json`, `stress_after.json`, `stress_bbh_solvers.json` | GSM8K / BBH / MBPP stress suites |
| `eval_gsm8k_core200.json` | GSM8K core baseline 15/200 |
| `eval_gsm8k_lora750.json`, `eval_gsm8k_tot4.json`, `eval_gsm8k_math2_s1500.json`, `eval_gsm8k_mathcot.json` | negative GSM8K experiments |
| `eval_mbpp_code2_n10.json`, `eval_mbpp_code3_n10.json`, `eval_mbpp_fb_n10.json` | negative MBPP experiments |
| `SUMMARY_final.md` | full experiment log and decisions |
