# LoopMoE s10 — final summary (2026-12-21)

## Final models (all backed up to `D:\loopmoe_backup_2026-12-21\`)

| role | checkpoint | official @512 (360) | notes |
|---|---|---|---|
| **core best** | `checkpoints/s10_ntk/init.pt` | **332/360 = 92.22%** | `s10_grpo1/step_0010` weights + dynamic-NTK RoPE + dynamic attention temperature; identical to base for sequences ≤1024 |
| tool-use specialist | `checkpoints/s10_ntk_tools/latest.pt` | 315/360 = 87.5% | s10_ntk init + selective tool SFT (experts frozen), **20/20 = 100%** search-tool calling |
| init / baseline | `checkpoints/s10_grpo1/step_0010.pt` | 332/360 = 92.22% | SFT + GRPO1; 100-task: truth 79 / knights 71 / code 80 |
| SFT base | `checkpoints/s10_st3_e17/latest.pt` | 91.1% | 100-task: truth 78 / knights 71 / code 80 |

Backup: D:\loopmoe_backup_2026-12-21 (199 files, 4.17 GB, SHA-256 verified). Raw corpora archive: D:\knowledge_raw.

## GRPO2 (hard70 mix, lr 2e-5, 50 steps, ~149 min, VRAM 2.08 GB)

official @512: step10 91.7 · step20 91.9 · step30 91.9 · step40 91.4 · step50 90.8
→ **no checkpoint beat 92.2%** (KL spike 0.485 at step 41 matched the drop to 90.8 at step 50). Best remains GRPO1 step_0010 (92.2%).

## Context extension 1024 → 8192 (and 16k)

| approach | official @512 | long NLL (held-out Gutenberg, 12 docs) 0-1k / 4-8k |
|---|---|---|
| static YaRN factor 4 + attn scale 1.1, selective FT (attn+router), 500 steps | **1.1%** (collapsed; attention+router moved ~5%) | (val leaked; discarded) |
| zero-shot static YaRN 4 | 92.2% preserved? NO (0-1k NLL 6.66 vs 5.49) | 6.66 / 7.16 |
| **dynamic NTK (α=8) + dynamic attention temperature (0.1·ln(T/1024))**, zero-shot | **92.22%** (bit-identical ≤1024) | **5.59 / 5.49** (flat) |
| same at 16384 tokens | — | NLL 5.62 (0-1k 5.83, 4-8k 5.64) |

Implementation: `ModelConfig.rope_dynamic_ntk`, `rope_ntk_factor`, `attn_temp_dynamic`; `_rope_cos_sin` / `Attention._eff_scale` scale only when total length > `rope_yarn_orig_len` (1024). `max_seq_len=32768` in `s10_ntk/init.pt`.
Notes: passkey retrieval 0/2 at 2k/4k/8k even with flat NLL (tiny model limitation — NLL is flat, but random-number recall is not reliable). 32k NLL test was too slow for 8 GB VRAM and skipped.

## Knowledge bases (`F:\knowledge\db\*, zstd docstore + external-content FTS5 detail=column`)

| group | docs | DB size | tools |
|---|---|---|---|
| wiki | 9,828,417 | 16.50 GB | search_wiki (Wikipedia EN/EL/Simple, WikiHow, Wikivoyage) |
| code | 4,353,602 | 10.20 GB | search_code (StackOverflow 30 files, ArchWiki, man pages) |
| science | 6,840,242 | 14.34 GB | search_science (FineWeb-Edu, Cosmopedia, arXiv, PubMed) |
| books | 152,552 | 7.34 GB | search_books (Gutenberg 37 files, OpenStax, SEP, LibreTexts) |
| general_qa | 1,218,682 | 1.31 GB | search_general_qa (ELI5, StackExchange ×8, Natural Questions) |
| **TOTAL** | **22,393,495** | **49.69 GB** | 5 tools in `loopmoe.knowledge` + `loopmoe.tools` + `agent.detect_tool_intent` |

Search latency 0.05–1.0 s (bm25 path + fast heuristic path for very common tokens; snippets built in Python). Raw data 48 GB archived on D:\knowledge_raw (F: has only DBs; 68.9 GB free).
Gated/unavailable: DevDocs (`nampdn-ai/devdocs.io` 401), the-stack-smol (401), 3 OpenStax Polish textbook files (404), roots wikivoyage (gated → used lecslab wikivoyage).

## Tool-use SFT (~1000+ examples)

`data/sft/search_tools_sft.jsonl`: 1120 new (560 scenarios × tool-call + answer with real observations) + 900 replay = 2020 examples.
- before SFT: tool call 0/20
- full SFT (504 steps, lr 1e-4): tool call 18/20 (90%) / 19/20 ckpt-300 (95%) but official @512 86.1–86.7%
- frozen-experts SFT (252 steps, lr 1.5e-4, 6.32M trainable): tool call **20/20 (100%)**, official @512 87.5%
- frozen-experts 100-step ckpt: tool call 14/20, official 88.6%

## Key files / scripts
- `src/loopmoe/knowledge.py`, `scripts/knowledge/{plan,download,download_hf,build_db,build_all,make_tool_sft}.py`
- `scripts/{longctx_make_val,longctx_make_train,longctx_eval,longctx_finetune,longctx_zeroshot,longctx_passkey,make_ckpt_variant,eval_search_tools,backup}.py`
- `src/loopmoe/{longctx.py}`, tests: `tests/test_knowledge.py`, `tests/test_longctx.py` (full suite 165+ tests pass)
- reports: `reports_s10/eval_*.json`, `longctx_zeroshot_clean.json`, `eval_search_tools_*.json`, `sft_*.log`, `longctx_ft_yarn4.log`

---

# Follow-up: passkey retrieval + CALC-routed logic (same day)

## 1. Passkey / multi-needle / long-RAG training (`scripts/longctx_retrieval_train.py`)

Synthetic examples: single passkey (40%), multi-needle colored doors (35%), almanac long-RAG facts (25%), 2k-8k context, answer-only loss; 400 steps, accum 2.

| run | base | trainable | steps | passkey (36 trials) | search tools | official @512 |
|---|---|---|---|---|---|---|
| before | s10_ntk_tools/latest.pt | — | — | 3/18 (17%) | 20/20 | 87.5% |
| plain attention projections (qkv+o_proj, 2.10M) | s10_ntk_tools | 2.10M | 400 (4.5m) | **36/36 = 100%** | 20/20 = 100% | 80.8% (step100 80.6%) |
| **gated long adapter rank 16** (active only T>1024, 98k params) | s10_ntk_tools | 98,304 | 300 (8.5m) | **36/36 = 100%** | **20/20 = 100%** | **87.8%** (short logits bit-identical to base) |
| **gated long adapter rank 16** | s10_ntk (92.2% core) | 98,304 | 150 (3.9m) | **34/36 = 94.4%** | 0/20 (core has no tool SFT) | **91.9%** (base 92.2%, short logits bit-identical) |

- `s10_ntk_la/step_0150.pt` = core 92.2% model + passkey 94.4% (no tool SFT).
- `s10_ntk_tools_la/step_0300.pt` = tool model (search tools 20/20) + passkey 100%, official 87.8%.
- Plain-attention passkey model: `s10_ntk_tools_passkey/step_0400.pt` (100% passkey, 20/20 tools, 80.8% official).

## 2. CALC-routed logic (`calc.py` bool/table modes + `scripts/make_logic_calc_sft.py`)

- CALC extended: `bool: A=1,B=0; expr` (~ & | ^), `table: A,B; expr` -> truth-table bits; `%` already supported. 90/90 random generator tasks verified (`tests/test_calc_bool.py`).
- SFT: 480 new examples (100 logic_mod + 70 logic_bool + 70 logic_truth scenarios × tool-call + answer) + 500 replay = 980; trained on `s10_ntk_tools/latest.pt` with frozen experts (6.32M trainable), 488 steps / 2.9 min → `checkpoints/s10_ntk_tools_logic/latest.pt`.
- Agent-mode held-out eval (15 per category, tools enabled):

| category | before | after |
|---|---|---|
| logic_mod | 8/15 (53%) | **15/15 (100%)** |
| logic_bool | 12/15 (80%) | **14/15 (93%)** |
| logic_truth | 3/15 (20%) | **13/15 (87%)** |
| **overall** | 23/45 (51.1%) | **42/45 (93.3%)** |

- Trade-off: search tools 17/20 (was 20/20), official @512 75.6% (was 87.5%).

## Final checkpoint menu

| role | checkpoint | official @512 | search tools | passkey | CALC logic (agent) |
|---|---|---|---|---|---|
| core best | `s10_ntk/init.pt` | **92.2%** | 0/20 | 17% | 51% |
| core + passkey | `s10_ntk_la/step_0150.pt` | **91.9%** | 0/20 | **94.4%** | 51% |
| tool specialist | `s10_ntk_tools/latest.pt` | 87.5% | **20/20** | 17% | 51% |
| tool + passkey (adapter) | `s10_ntk_tools_la/step_0300.pt` | 87.8% | **20/20** | **100%** | 51% |
| tool + passkey (plain attn) | `s10_ntk_tools_passkey/step_0400.pt` | 80.8% | **20/20** | **100%** | — |
| tool + logic CALC | `s10_ntk_tools_logic/latest.pt` | 75.6% | 17/20 | 17% | **93.3%** |

---

# Second follow-up: LoRA adapters, RUN_PY, reranker, dispatcher

## Reranker (CPU cross-encoder, 0 VRAM)
- `cross-encoder/ms-marco-TinyBERT-L-2-v2` (17.5 MB, 4.39M params) in `F:/knowledge/reranker/tinybert`; `src/loopmoe/reranker.py`, integrated in `knowledge.search_db` (FTS5 top-10 -> rerank -> top-k). First call ~5 s (load), then ~0.1-1.1 s per query incl. FTS.
- Retrieval quality improves (photosynthesis -> "Photosynthesis" article; moby dick -> Moby-Dick book; sky blue -> top ELI5). Answer eval on `s10_ntk_tools_la`: k=2 18/20 (same; 2 remaining failures are model query/answer generation errors, not retrieval); k=1 (reranked top-1) **19/20**.

## LoRA #1 calc_logic (rank 32, 196,608 params, 366 steps / 2.9 min) on `s10_ntk_tools_la/step_0300.pt`
- logic agent: **37/45 = 82.2%** (mod 15/15=100%, bool 11/15=73%, truth 11/15=73%) vs 51.1% baseline (full-SFT reference 93.3%).
- search tools **20/20 = 100%** preserved, passkey 18/18 preserved, official (LoRA active) 85.0% vs 87.8% base.
- rank 16 variant: 80.0% logic, 17/20 tools, 18/20 passkey.
- checkpoint: `checkpoints/s10_ntk_tools_la_lora32/latest.pt` (adapter active = calc_logic).

## LoRA #2 run_py_multihop (rank 32, 196,608 params, 336 steps / 2.9 min) on lora32 ckpt
- `RUN_PY(code)` sandbox (`src/loopmoe/tools/runpy.py`): AST whitelist + subprocess `python -I -S` + 6 s timeout; `ERROR: ...` observations; Agent loop now allows up to `max_tool_steps` model-initiated tool calls (multi-hop).
- `data/sft/runpy_sft.jsonl`: 904 examples (120 knights brute-force, 70 error-recovery multi-hop, 70 python-output, 350 replay).
- agent eval (30 held-out tasks): **py_output 0/10 -> 10/10 (100%)**, **error_recovery 0/8 -> 6/8 (75%)** with 16 tool calls (2-hop retries), logic_knights 4/12 -> 4/12 (no gain; solver template generation errors). code_output C programs unchanged (RUN_PY is Python-only; no C compiler installed).
- checkpoint with BOTH adapters: `checkpoints/s10_ntk_tools_la_lora_final/latest.pt` (calc_logic + run_py_multihop + gated long adapter).

## Dispatcher (`src/loopmoe/dispatcher.py`, `scripts/eval_dispatcher.py`)
Rules: long context >1024 -> tool model (lora None, direct); code exec -> tool + run_py_multihop (agent); logic_mod/bool/truth -> tool + calc_logic (agent); knowledge/search/helper tools -> tool (agent); everything else -> core `s10_ntk/init.pt` (direct).
End-to-end eval (`reports_s10/eval_dispatcher.json`):
- **official synthetic 360: 334/360 = 92.8%** (routes: 335 pure_reasoning -> core, 25 logic_calc -> tool+calc_logic)
- **passkey 9/9 = 100%** (2k/4k/8k x depths)
- **logic_calc 37/45 = 82.2%** (mod 15/15, bool 11/15, truth 11/15)
- search tools in full agent loop: tool_call 18/20, answer 15/20 (standalone eval_search_tools: 20/20 calls, 18/20 answers)

Final menu additions:
| role | checkpoint | notes |
|---|---|---|
| tool + passkey + LoRA calc_logic | `s10_ntk_tools_la_lora32/latest.pt` | 82.2% CALC logic, 20/20 search tools, 18/18 passkey, 85.0% @512 |
| tool + passkey + LoRA calc_logic + LoRA run_py | `s10_ntk_tools_la_lora_final/latest.pt` | + py_output 10/10, error recovery 6/8 |
| dispatcher (core + tool) | `loopmoe.dispatcher.Dispatcher` | 92.8% official, 100% passkey, 82.2% CALC logic |

---

# Third follow-up: RUN_PY helpers, NOTE scratchpad, ToT, TDD LoRA, hard-negative GRPO

## RUN_PY helpers + run_py_multihop v3 (rank 32, 10 epochs, 540 steps, 4.5 min)
- Sandbox helpers: `implies(a,b)`, `iff(a,b)`, `exact(k, cond)` (lambdas now allowed), `solve_knights(names, rules)` and single-string `solve_knights(text)` (parses statements, prints the answer sentence or list of assignments).
- `data/sft/runpy_sft_v2.jsonl`: 862 examples = 100 helper-knights scenarios (200 ex) + 662 old non-knights examples.
- Eval (`eval_runpy_v3.json`, 30 held-out tasks): **logic_knights 4/12 -> 12/12 = 100%**, py_output 10/10, error_recovery 7/8 (88%), **overall 29/30 = 96.7%** (from 13.3% baseline). Checkpoint `s10_ntk_tools_la_lora_v3/latest.pt`.
- v2 single-string helper failed (3/12) because 2-arg name list was mis-copied; v3 single-string fixed it.

## Step 1: inference code (0 training)
- `NOTE(key, value)` tool (`src/loopmoe/tools/notes.py`) + `[VERIFIED NOTES: ...]` injected into the final-answer prompt; tool observations auto-noted; Agent clears notes per run (`tests/test_agent_notes.py`).
- Tree-of-Thoughts with execution verifier (`AgentConfig.tot_samples`, `tot_temperature=0.7`): samples N candidates, executes tool calls in the sandbox, drops ERROR, requires a strict majority (>=2 and >half) among valid tool observations (or direct answers) else falls back to greedy.
- Eval: logic_calc 45 tasks with calc_logic LoRA: greedy 82.2% -> **ToT=4 86.7%** (truth 73->87%, bool 73%, mod 100%). On RUN_PY tasks (knights/py_output/error recovery) ToT is not used: greedy is already 96.7% and ToT sampling hurts error-recovery trajectories (first call errors by design).

## Step 2: LoRA #3 tdd_code (rank 32, 196k params, 104 steps / 1.1 min)
- `scripts/make_tdd_sft.py`: 208 examples (90 scenarios: write function -> RUN_PY(asserts + print("OK")) -> Answer), 28 buggy-first auto-fix variants. Sandbox now allows `assert`.
- Eval (`eval_tdd.py`, 10 unseen functions): **0/10** — the 144M model memorizes the 12 training families but cannot synthesize correct lambdas for unseen functions. Routing rule added (`tdd_code` intent) and tested.

## Step 3: stress tests + hard-negative GRPO
- `scripts/stress_eval.py` through Dispatcher (ToT=4 on logic_calc, notes, all LoRAs):
  - GSM8K (40): **4/40 = 10.0%**
  - BBH (60): boolean_expressions 0/15, object_counting 1/15, multistep_arithmetic_two 0/15, logical_deduction_three_objects 0/15 -> **1/60 = 1.7%**
  - MBPP (30): **0/30 = 0%**
  - 125 failures collected -> `data/hardneg/hardneg_all.jsonl` (95 usable numeric/exact).
- `scripts/run_grpo_hardneg.py`: 12 steps, group_size 8, 2 prompts/step, new rank-32 LoRA `hardneg` on top of v4 checkpoint; reward +1 correct with tool, 0 correct without tool or wrong with tool, -0.5 wrong without tool; KL beta 0.02. Ran 884 s: correct rate 0.00-0.06 per step, KL 0.001-0.058, grad norm 0.14-0.55. Val: **0/14 -> 0/14** (tool use 12 -> 11). No measurable accuracy gain (hard-negatives are unsolved by the 144M model; only the tool-use penalty signal is active).
- Checkpoints: `s10_ntk_tools_la_lora_v4/latest.pt` (calc_logic + run_py_multihop + tdd_code + long adapter), `s10_ntk_tools_la_lora_hardneg/latest.pt` (+ hardneg adapter). Dispatcher DEFAULT_TOOL = v4.

---

# Fourth follow-up: 7-step plan (strict isolation, workspace tools, 2 LoRAs, stress fixes)

## Steps 1-4 (done)
- Step 1 strict adapter isolation: dispatcher selects one adapter at a time on the frozen base (`s10_ntk_tools_la/step_0300.pt` + gated passkey adapter): core = all LoRA OFF; search/knowledge/long-context = tool model, lora None; CALC logic = `calc_logic`; code exec/knights/multi-hop = `run_py_multihop`; TDD code = `tdd_code`; multi-file = `architect`. `tests/test_dispatcher.py` (7 tests).
- Step 2 RUN_PY prelude: `implies(p,q)`, `iff(p,q)`, `exact(k, *conds)`; `NOTE(key, value)` scratchpad with auto-note + `[VERIFIED NOTES: ...]` injection (from Step 1 inference work).
- Step 3 ToT N=4 wired in `Dispatcher` for the `logic_calc` route (`tot_samples=4, temp=0.7`); logic 82.2% -> 86.7%. Not applied to runpy routes (hurts greedy 96.7%).
- Step 4 workspace tools `src/loopmoe/tools/workspace.py`: `WRITE_FILE(path, code)`, `READ_SYMBOL(path, name)`, `REPO_MAP()`, `RUN_TESTS()` (pytest, 120 s timeout, workspace-confined paths). Registered in TOOL_NAMES/TOOLS_BLOCK; `tests/test_workspace.py` 2 tests.

## Step 5: LoRA `tdd_code` + LoRA `architect` (rank 32 each)
- `tdd_code` (208 ex, 104 steps / 1.1 min): eval 10 unseen functions **0/10** (memorizes 12 families, cannot synthesize new lambdas).
- `scripts/make_architect_sft.py`: 330 examples (35 scenarios x 5 projects: spec.json -> tests -> RUN_TESTS FAILED -> module -> RUN_TESTS PASSED -> Answer; + 120 tdd replay). Trained 168 steps / 2.7 min -> `checkpoints/s10_ntk_tools_la_lora_v5/latest.pt` (calc_logic + run_py_multihop + tdd_code + architect).
- Eval (`scripts/eval_architect.py`, 2 unseen projects): **0/2**, 0 tool calls — model emits degenerate `TOOL: WRITE__TESTS(...)` on unseen descriptions. Dispatcher rule + DEFAULT_TOOL = v5.

## Step 6: routing/format fixes after stress-suite diagnosis
- Dispatcher additions: BBH `boolean_expressions` (True/False + and/or/not ending in "is"), `multistep_arithmetic_two` (arithmetic ending in "="), BBH logical-deduction prompt, long real math word problems (>180 chars, math keywords, ends with "?", excludes official "Read the story" story_qa). Official 360 routing unchanged for core categories (all math_word/story_qa still core; only 25 logic_calc + 3 knights leave core).
- `scripts/stress_eval.py` parsers: True/False canonicalization (last true/false token), `(A)` choice canonicalization, multi-line MBPP code extraction from final text (no longer rejects multi-line; `RUN_PY` supports multi-line + `import math` now, math attributes allowed).
- Probe finding: routing alone does NOT fix GSM8K/BBH/MBPP — forced tool+`run_py_multihop` on GSM8K/BBH prompts often calls `search_code`/`search_general_qa` instead of RUN_PY, or emits malformed RUN_PY code; MBPP with `tdd_code` emits garbage lambdas. The 144M model does not generalize tool selection to OOD phrasings.
- `stress_after` (same 40/60/30 subset, seed 2027): GSM8K **1/40 = 2.5%** (was 4/40; 21 long word problems routed to tool got 0 — routing hurt, so the math-word rule was reverted to core), BBH boolean_expressions **3/15 = 20%** (was 0/15), object_counting 1/15, multistep_arithmetic_two 0/15, logical_deduction_three_objects **3/15 = 20%** (was 0/15) -> BBH **7/60 = 11.7%** (was 1/60), MBPP **0/30**. 122 failures -> `data/hardneg/hardneg_after.jsonl` (92 usable numeric/exact).
- Why the remaining gap: the 144M tool model on OOD prompts often calls `search_code`/`search_general_qa` instead of RUN_PY, emits malformed RUN_PY code, or (for MBPP) garbage lambdas. Routing/format fixes helped BBH (+10 pts) but code/math synthesis is the real ceiling.
- Step 7 (second round): `run_grpo_hardneg.py` on the 92 post-fix failures, 12 steps, group_size 8, new rank-32 LoRA `hardneg` on v5 -> `checkpoints/s10_ntk_tools_la_lora_v5_hardneg/latest.pt` (`reports_s10/grpo_hardneg_after.log`). Val: 0/13 -> 0/13 (tool use 12 -> 12): again no measurable gain.

## Fifth follow-up: "find a solution to raise it"
- **Deterministic symbolic solvers** (`src/loopmoe/tools/solvers.py`, wired as Dispatcher mode `solver`):
  - boolean expressions (`... is`) -> RUN_PY eval; arithmetic expressions ending in `=` -> RUN_PY eval;
  - BBH 3-object ordering puzzles -> constraint parsing + permutation solver + option evaluation;
  - object counting -> item/count parser + category lexicon (fruits, vegetables, musical instruments, animals, objects).
  - Verified on ALL 250 rows of each BBH task: **boolean 250/250, multistep_arith 250/250, logical_deduction 250/250, object_counting 250/250 (1000/1000)**.
  - End-to-end 60-task stress subset through the Dispatcher: **BBH 60/60 = 100%** (`reports_s10/stress_bbh_solvers.json`), up from 1/60 before fixes. These are exact tool-layer solvers, not the 144M neural model.
- **GSM8K SFT**: downloaded GSM8K train (7473); `scripts/make_gsm8k_sft.py` builds RUN_PY calculation-chain trajectories from solution annotations -> 7001 problems / 14002 examples (`data/sft/gsm8k_sft.jsonl`); LoRA `gsm8k` (rank 32) trained 750 steps (~1 epoch, killed early; 1000-step ckpt interrupted) -> `checkpoints/s10_ntk_tools_la_lora_v6`. Eval on the 40-task stress subset (`eval_gsm8k_lora750.json`): **2/40 = 5.0%** (core baseline 4/40 = 10%). Tool-call compliance 38/40, but the generated arithmetic chains are wrong (144M reasoning ceiling) -> adapter not routed.
- **MBPP SFT**: downloaded MBPP full/sanitized train+val+prompt; `scripts/make_mbpp_sft.py` keeps 421/474 tasks whose canonical code+asserts run OK in RUN_PY -> 842 examples (`data/sft/mbpp_sft.jsonl`); LoRA `mbpp_code` (rank 32, 416 steps / 6.0 min) on v6 -> `checkpoints/s10_ntk_tools_la_lora_v7` (calc_logic, run_py_multihop, tdd_code, architect, gsm8k, mbpp_code). Eval 10-task subset (`eval_mbpp_v7_n10.json`): **0/10** — model learned TOOL/Answer format but hallucinates wrong function names/bodies on unseen tasks. Dispatcher DEFAULT_TOOL = v7; MBPP route -> `mbpp_code` (measured 0, kept for completeness).
- `AnswerGrammar` text limit raised 96 -> 900 chars so long code answers are not truncated.
- GSM8K self-consistency on core (K=5, temp 0.7) tested and killed at 20/40 tasks: **1/20 correct** (not adopted; greedy core 4/40 = 10% is better).
- Combined stress subset (GSM8K 40 + BBH 60 + MBPP 30): **5/130 = 3.8% -> 64/130 = 49.2%** (GSM8K 4/40 core, BBH 60/60 solvers, MBPP 0/30). BBH is solved by deterministic tool-layer solvers (1000/1000 across all 250 rows x 4 tasks); GSM8K/MBPP remain at the 144M model's reasoning/code-synthesis ceiling.

## Sixth follow-up: execution of the "with what we have" plan
- MBPP prompt bug fixed: standard MBPP (BigCode/InCoder) gives the description + first test example in the prompt (`test_list[0]`) so the function name is known; our earlier stress/eval omitted it. `stress_eval.py`, `eval_mbpp_lora.py`, `eval_mbpp_feedback.py`, `make_mbpp_sft.py` updated. Existing mbpp_code adapter still 0/10 with the fixed prompt (trained without example test).
- MBPP execution-guided best-of-N + error feedback (`scripts/eval_mbpp_feedback.py`, K=2, 1 fix round): **0/10**, self-test passed 0/10 — model cannot repair its code.
- GSM8K expanded baseline (seed 2027, n=200): core **15/200 = 7.5%** (`eval_gsm8k_core200.json`).
- Synthetic data:
  - `scripts/make_synth_math_sft.py`: 18 scenario templates, 2-5 steps, varied names/units/distractors, RUN_PY chains + multi-step CALC trajectories; 20k problems -> 53,880 examples (8k -> 21,517); plus GSM8K train multi-step CALC 6,999 problems -> 29,845 examples. Mix `math_mix2_sft.jsonl` = 71,964 examples (~21M tokens incl. replay).
  - `scripts/make_synth_code_sft.py`: 31 function families, random names/tests, standard MBPP-style prompt with Example test, error-fix variants; 8,000 tasks -> 18,394 examples; `code_mix_sft.jsonl` = 19,236 examples (7.61M tokens) with MBPP train 842.
- Training: LoRA `code2` (rank 32) on v7 over `code_mix_sft.jsonl` (2 epochs, 2404 steps, 15.22M tokens, 24.7 min, loss 0.04) -> `checkpoints/s10_ntk_tools_la_lora_v8`. Eval 10 tasks (`eval_mbpp_code2_n10.json`): **0/10** — the model learned syntax errors / copied the `return None` buggy variant from the error-recovery examples (harmful pattern), so buggy-first data was removed.
- New `scripts/make_synth_code_oneline_sft.py`: single-line `def f(...): return ...` tasks (31 families converted + 15 extra one-line families + 32 MBPP train one-liners) -> 6,032 tasks / 12,064 examples (`data/sft/code_oneline_sft.jsonl`), no buggy variants — much easier for the 144M to emit without newline escaping.
- `math2` LoRA (rank 32) on v8 over `math_mix2_sft.jsonl` (71,964 examples, 21.67M tokens, 4498 steps planned, ~9k tok/s); killed at step 1500 (~1/3 epoch) to evaluate early; checkpoint `ckpt_0001500.pt`. Eval 40 tasks (`eval_gsm8k_math2_s1500.json`): **0/40** — model makes 1 CALC/RUN_PY call with a wrong equation (rarely 2 steps), then answers the observation.
- `code3` LoRA (rank 32) on v9 over `code_oneline_sft.jsonl` (12,064 examples, 4.23M tokens, 2 epochs / 1508 steps, 14.1 min, loss 0.015) -> `checkpoints/s10_ntk_tools_la_lora_v10`. Eval 10 tasks (`eval_mbpp_code3_n10.json`): **0/10** — outputs clean one-line defs but with wrong semantics (e.g. `is_undulating` returns digit sum, `comb_sort` returns chunks): the 144M maps function-name/description patterns to memorized families instead of solving unseen tasks.
- `mathcot` LoRA (rank 32) on the core `s10_ntk/init.pt` over GSM8K train plain CoT (`gsm8k_cot_sft.jsonl`, 7,473 examples, 1.37M tokens, 3 epochs / 1401 steps, 10.6 min) -> `checkpoints/s10_ntk_lora_mathcot`. Eval 40 tasks plain (`eval_gsm8k_mathcot.json`): **0/40** (predictions are wrong numbers; loss ended at 0.47).
- **Conclusion of the "with what we have" round**: on the 144M LoopMoE, none of the four new adapters (code2, code3, math2, mathcot) improved GSM8K or MBPP on held-out tasks. Best remains: GSM8K core **15/200 = 7.5%** (4/40 = 10% on the 40 subset), BBH **60/60 = 100%** via deterministic solvers, MBPP **0/30** (and 0/10 with the corrected standard prompt that includes the first example test). The model learns the output format/patterns but cannot generalize reasoning/code synthesis to unseen problems at 144M; a larger model (3B sidecar/teacher) or 350M+ width scaling with much more data is needed for a real jump.

## Seventh follow-up: cleanup + portfolio + daily-use UI
- Dispatcher trimmed to winning components only: `DEFAULT_TOOL = checkpoints/s10_ntk_tools_la_lora_v3/latest.pt` (calc_logic + run_py_multihop, plus base gated passkey adapter); removed routing for tdd_code, architect, mbpp_code, gsm8k, math2, mathcot, code2, code3; deleted local bad checkpoint dirs v8/v9/v10 and s10_ntk_lora_mathcot.
- **Prompt regression found and fixed:** adding NOTE/workspace tools to `sft.TOOLS_BLOCK` degraded `run_py_multihop` knights from 12/12 to 3/12; restoring the training-time TOOLS_BLOCK restored eval_runpy to **29/30 = 96.7%** (knights 12/12, py_output 10/10, error recovery 7/8). Logic ToT recheck with restored prompt: 38/45 = 84.4% (best 39/45 = 86.7% with NOTE prompt).
- New CLI: `src/loopmoe/cli.py`, `scripts/chat.py`, `start_chat.bat` (ask + interactive chat, route/tool trace, --json).
- New Web UI: `src/loopmoe/portfolio_webui.py` + `scripts/serve_ui.py` + `start_ui.bat` (http://127.0.0.1:7899/, offline single-page portfolio/chat; status API reports 144,729,600 total / 22,984,294 active params, adapters calc_logic+run_py_multihop, ~1.1-1.6 GB VRAM reserved; chat API verified for solver and calc_logic+ToT routes).
- README rewritten as portfolio (architecture, benchmarks, honest limits, negative results, quickstart, repo layout); `.gitignore` added; local git repo initialized and committed (no remote/push).
- RUN_PY sandbox extended: literal `\n` escapes decoded for single-line TOOL calls; safe stdlib modules pre-injected (`math, re, collections, heapq, itertools, bisect, cmath, operator, string, functools`) with import-line rewriting; expanded safe method whitelist.

---

## Eighth follow-up: continued pretraining 390M + SFT replay + rebuild (2026-12-23, adopted)

Continued pretraining on `data/shards/pretrain_v2/manifest.json` (1.48B tokens, 38 streams):
- 100M run (`s10_ntk_contpretrain_100m/latest.pt`): 100.01M tokens, 12,208 steps, 272.0 min, lr 1e-4, warm-start from `s10_ntk/init.pt`, grad checkpointing ON, seq 1024, micro-batch 4, grad-accum 2. Fast pre-gate: held-out NLL 5.5871 -> 3.9153; official mini 54/60.
- 290M run (`s10_ntk_contpretrain_500m/latest.pt`): 290.00M tokens, 35,401 steps, 582.9 min (~9.7h), final loss ~1.66, avg ~8.3k tok/s, warm-start from 100M latest with fresh optimizer/EMA, seed 2028. Fast post-gate: NLL 3.8143; MMLU 28/100, ARC 26/100, Hella 25/100, Wino 59/100, GSM8K 0/20, official mini 57/60.
- Fixed resume bugs: `scripts/train_pretrain.py` loads `model_config` from resume checkpoint when `--resume` is set and `--init-ckpt` absent; `src/loopmoe/trainer.py` `load_checkpoint` passes CPU uint8 RNG states to `torch.cuda.set_rng_state_all`.
- Full eval of pre-SFT 500m base (`lm_eval_loopmoe_500m.json`, `eval_official_500m.json`): MMLU 24.65% (1140), ARC-Easy 30.8%/33.0% norm (500), HellaSwag 34.2%/36.8% norm (500), WinoGrande 48.0% (500), TruthfulQA MC1 26.33% (300), GSM8K 200 strict 2.0%/flex 3.5%; official 360 325/360 = 90.28% (down from 92.22%).
- SFT replay 1 (`data/sft/recovery_mix.jsonl`, 16k random from `s10_st4_e5.jsonl`, lr 5e-5, 999 steps, 2.64M tokens, 14.9 min) -> `s10_ntk_contpretrain_500m_sft`: official 330/360 = 91.67%; NLL 4.2235; MMLU 25/100, ARC 22/100, Hella 23/100, Wino 55/100, official mini 56/60.
- SFT replay 2 (`data/sft/recovery_mix2.jsonl`, 6,000 targeted examples: code_output 2500, logic_truth 1500, logic_mod 800, logic_gcd 500, math_sub 400, story_qa 300; lr 2e-5, 374 steps, 1.36M tokens, 7.4 min) -> **`s10_ntk_contpretrain_500m_sft2/latest.pt` = adopted core**: official **338/360 = 93.89%**; NLL 4.3236; MMLU 28/100, ARC 22/100, Hella 26/100, Wino 53/100, GSM8K 0/20, official mini 58/60 = 96.7%.
- Rebuilt tool stack on adopted core:
  1. search-tools SFT (frozen experts, 252 steps / 2 epochs, 0.93M tokens, 2.1 min, lr 1.5e-4) -> `s10_ntk_500m_tools/latest.pt`
  2. gated passkey adapter (rank 16, 98,304 params, 300 steps, 445 s, lr 5e-4) -> `s10_ntk_500m_tools_la/step_0300.pt`
  3. LoRA `calc_logic` (rank 32, 366 steps, 1.29M tokens, 3.1 min, lr 7e-4) -> `s10_ntk_500m_tools_la_lora32/latest.pt`
  4. LoRA `run_py_multihop` v3 (rank 32, 540 steps, 2.10M tokens, 4.7 min, lr 7e-4) -> **`s10_ntk_500m_tools_la_lora_v3/latest.pt` = adopted tool**
- Regression gates on adopted stack: search tools standalone 19/20 calls & 19/20 answers; passkey standalone 32/36 = 88.9%; calc_logic 43/45 = 95.6% (greedy & ToT=4; mod 15/15, bool 13/15, truth 15/15); run_py standalone 30/30 = 100% (knights 12/12, py_output 10/10, error recovery 8/8); Dispatcher (`eval_dispatcher_new.json`): official **343/360 = 95.3%** (routes pure 332, logic_calc 25, code_execution 3), search tools 17/20 calls & 16/20 answers, logic 43/45, passkey 9/9, knights 12/12, multi-hop 7/8.
- Dispatcher defaults switched to `s10_ntk_contpretrain_500m_sft2/latest.pt` (core) and `s10_ntk_500m_tools_la_lora_v3/latest.pt` (tool); `serve_ui.py`, `eval_dispatcher.py`, `public_bench.py` defaults updated; Web UI benchmark strings updated.
- Release checkpoints: `scripts/make_release_ckpt.py` bakes EMA shadow into weights and strips optimizer (`core_500m_sft2.pt` 568.1 MiB, `tool_500m_v3.pt` 570.0 MiB); `scripts/verify_release_ckpt.py` confirms bit-identical logits (0.0 diff) for core and tool (all LoRAs); release core official 360 re-run = **338/360 = 93.89%** (`eval_official_release_core.json`). Published in GitHub release v1.1.
- Tests: 192 passed, 1 skipped.
