# LoopMoE s10 — Detailed benchmarks & ablations

All numbers were measured locally on an RTX 3070 Ti (8 GB VRAM, 32 GB RAM) with fixed
seeds/task sets. Raw reports live in `reports_s10/` (JSON + logs).

---

## 1. Dispatcher end-to-end (`eval_dispatcher.json`)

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

## 2. CALC logic LoRA (`eval_logic_calc.py`, 45 held-out tasks)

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

## 3. RUN_PY agent eval (`eval_runpy.py`, 30 held-out tasks)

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

## 4. Other suites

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
| `eval_dispatcher.json` | official 360 routing, search tools, CALC logic, passkey, runpy intents |
| `eval_logic_tot4.json`, `eval_logic_tot4_recheck.json` | CALC logic greedy/ToT |
| `eval_runpy_v3.json`, `eval_runpy_v3_recheck.json` | RUN_PY knights/py_output/error recovery |
| `eval_search_tools_*.json` | standalone search tools with/without reranker |
| `stress_before.json`, `stress_after.json`, `stress_bbh_solvers.json` | GSM8K / BBH / MBPP stress suites |
| `eval_gsm8k_core200.json` | GSM8K core baseline 15/200 |
| `eval_gsm8k_lora750.json`, `eval_gsm8k_tot4.json`, `eval_gsm8k_math2_s1500.json`, `eval_gsm8k_mathcot.json` | negative GSM8K experiments |
| `eval_mbpp_code2_n10.json`, `eval_mbpp_code3_n10.json`, `eval_mbpp_fb_n10.json` | negative MBPP experiments |
| `SUMMARY_final.md` | full experiment log and decisions |
