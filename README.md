# LoopMoE s10 — Neuro-Symbolic Agent System (144.7M, from scratch)

A complete, **from-scratch** looped Mixture-of-Experts language-model system built on a single
consumer GPU (NVIDIA RTX 3070 Ti, 8 GB VRAM, 32 GB RAM) with **no pretrained weights** and a
custom byte-level BPE tokenizer (8,192 tokens). It combines a 144.7M-parameter looped MoE
backbone, switchable LoRA specialists, deterministic symbolic solvers, a 22.4M-document offline
knowledge base, sandboxed Python execution, FSM-guided decoding and a rule-based Dispatcher.

| | |
|---|---|
| **Parameters** | **144.73M total / ~22.98M active per token** |
| **Runtime VRAM** | **~1.1–1.6 GB** (measured reserved; ~2.1 GB during GRPO training) |
| **Architecture** | 2 looped blocks × 3 loops, d_model 512, 8 heads, 20 routed experts (top-2) + 1 shared, d_ff 2048 |
| **Context** | dynamic NTK RoPE (α=8) + dynamic attention temperature: 8k–16k tokens, gated passkey adapter (rank 16) |
| **Official synthetic benchmark** | **343/360 = 95.3%** through the Dispatcher (core alone 338/360 = 93.9%) |
| **BBH (4 tasks)** | **1000/1000 = 100%** via deterministic symbolic solvers (not the neural model) |
| **Knowledge** | 22,393,495 docs / 49.69 GB across 5 offline SQLite+FTS5 databases + CPU TinyBERT reranker |
| **Tests** | 192 passed, 1 skipped |

> **Honest scope:** the system is excellent at structured reasoning, symbolic logic, tool use,
> retrieval and long-context passkey tasks. **GSM8K (15/200 = 7.5% on the legacy core; 0/20 on
> the new core micro-eval) and MBPP (0/30) are the known limits of the 144M model** — see
> [Benchmarks](#benchmarks-measured) and [Limits & negative results](#limits--negative-results).

---

## Quickstart

Requirements: Windows/Linux, Python 3.12, PyTorch (CUDA for GPU), numpy, pyarrow, pytest.
The local venv is `.venv`.

```powershell
# CLI — one-shot
.\.venv\Scripts\python.exe scripts\chat.py ask "What is the remainder when 41 is divided by 2?"
.\.venv\Scripts\python.exe scripts\chat.py ask "False and not True and True and False is"

# CLI — interactive
start_chat.bat
# or
.\.venv\Scripts\python.exe scripts\chat.py chat

# Web UI (offline, self-contained HTML, port 7899)
start_ui.bat
# or
.\.venv\Scripts\python.exe scripts\serve_ui.py --port 7899
# then open http://127.0.0.1:7899/
```

The CLI/Web UI load the two winning checkpoints:

- **Core:** `checkpoints/s10_ntk_contpretrain_500m_sft2/latest.pt` (93.9% official; 390M-token continued pretraining + SFT replay; plain reasoning, all LoRA off)
- **Tool:** `checkpoints/s10_ntk_500m_tools_la_lora_v3/latest.pt` (new base + search-tools SFT + gated passkey adapter + `calc_logic` + `run_py_multihop` v3)

### Download model weights

The tokenizer (`data/tokenizer.json`) and lookup table (`data/lookup.json`) are in the repo.
The current weights are attached to GitHub Release
[`v1.1`](https://github.com/sdx1995-max/loopmoe-s10/releases/tag/v1.1) (500m continued-pretraining
stack, weights-only with EMA baked in; verified bit-identical logits to the training checkpoints):

| File | Size | Place at |
|---|---|---|
| [`core_500m_sft2.pt`](https://github.com/sdx1995-max/loopmoe-s10/releases/download/v1.1/core_500m_sft2.pt) | 568 MB | `checkpoints/s10_ntk_contpretrain_500m_sft2/latest.pt` |
| [`tool_500m_v3.pt`](https://github.com/sdx1995-max/loopmoe-s10/releases/download/v1.1/tool_500m_v3.pt) | 570 MB | `checkpoints/s10_ntk_500m_tools_la_lora_v3/latest.pt` |

Legacy Release [`v1.0`](https://github.com/sdx1995-max/loopmoe-s10/releases/tag/v1.0) keeps the
earlier checkpoints (`s10_ntk/init.pt` 92.2% official and `s10_ntk_tools_la_lora_v3/latest.pt`):

| File | Size | Legacy placement |
|---|---|---|
| [`init.pt`](https://github.com/sdx1995-max/loopmoe-s10/releases/download/v1.0/init.pt) | 568 MB | `checkpoints/s10_ntk/init.pt` |
| [`latest.pt`](https://github.com/sdx1995-max/loopmoe-s10/releases/download/v1.0/latest.pt) | 556 MB | `checkpoints/s10_ntk_tools_la_lora_v3/latest.pt` |

To run with the legacy v1.0 files, pass `--core` / `--tool` explicitly or place them at the
legacy paths.

---

## Benchmarks (measured)

All numbers are from the local evaluation reports in `reports_s10/`. Task sets and seeds are fixed.

| Suite | Result | Notes |
|---|---|---|
| Official synthetic 360 (Dispatcher) | **343/360 = 95.3%** | core 338/360 = 93.9%; 25 logic tasks routed to `calc_logic` |
| Held-out NLL (continued-pretrain core) | **4.32** (was 5.59 before 390M tokens) | 100M checkpoint 3.92, pre-SFT 500m 3.81 |
| BBH boolean_expressions | **250/250 = 100%** | deterministic symbolic solver |
| BBH multistep_arithmetic_two | **250/250 = 100%** | deterministic symbolic solver |
| BBH logical_deduction_three_objects | **250/250 = 100%** | deterministic symbolic solver |
| BBH object_counting | **250/250 = 100%** | deterministic symbolic solver |
| Long-context passkey 2k–8k | **9/9 dispatcher · 32/36 standalone = 88.9%** | tool base + gated long adapter (active only T > 1024) |
| Long-context NLL (held-out) | **5.49 @ 8k / 5.62 @ 16k** | flat vs short-context |
| Search tools (20 held-out) | **19/20 calls** standalone (17/20 calls, 16/20 answers in dispatcher); **19/20 top-1** with TinyBERT reranker | 22.4M-doc offline retrieval |
| CALC logic (45 tasks) | **43/45 = 95.6%** (greedy & ToT=4) | mod 15/15, bool 13/15, truth 15/15 |
| RUN_PY agent eval (30 tasks) | **30/30 = 100%** | knights 12/12, py_output 10/10, error recovery 8/8 |
| GSM8K test subset (200 tasks) | **15/200 = 7.5%** | legacy core, greedy (new core micro-eval 0/20) |
| MBPP sanitized test (30 tasks) | **0/30** | 144M model limit (standard prompt incl. example test) |
| Stress subset combined (130) | **64/130 = 49.2%** | GSM8K 4/40, BBH 60/60 (solvers), MBPP 0/30 |

The official synthetic benchmark covers math, logic, English story QA, code-output prediction and
instruction-following tasks (360 tasks, seed 90210). BBH is solved by exact tool-layer solvers; the
neural model handles the rest.

Full ablation tables (LoRA v1→v3 RUN_PY evolution, CALC logic per-category before/after, ToT=4,
Dispatcher breakdown, prompt-sensitivity notes) are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

Public benchmark lite suite (MMLU, ARC-Easy, HellaSwag, WinoGrande, TruthfulQA, GSM8K, HumanEval,
MBPP, BBH, IFEval) against SmolLM2-135M / GPT-2 124M / Qwen2.5-0.5B, plus official
`lm-evaluation-harness` cross-check: [`docs/PUBLIC_BENCHMARKS.md`](docs/PUBLIC_BENCHMARKS.md).

---

## Architecture

```
tokens ──► embedding ──► loop 1..3: [ block 0, block 1 ] ──► RMSNorm ──► lm_head
                               │
                               ├── Attention: 8 heads × 64, RoPE (θ=10000)
                               │     dynamic NTK α=8 + dynamic attention temperature (T > 1024)
                               │     gated long-context adapter (rank 16, active only T > 1024)
                               └── MoE FFN: 20 routed SwiGLU experts (top-2) + 1 shared
                                     aux load-balance loss + router z-loss
```

- **Looped transformer:** 2 blocks applied 3 times with learned `loop_emb[t]` and input gating.
- **Sparse MoE:** 20 routed experts + 1 shared, top-2 routing → 144.7M total but only ~23M active per token.
- **Dynamic NTK + dynamic temperature:** zero-shot context extension to 8k/16k while remaining
  bit-identical to the base model for T ≤ 1024 (core official stays ~93.9%).
- **Gated passkey adapter:** 98,304 parameters, active only above 1024 tokens; short-context
  logits are bit-identical to the base tool model (87.8% official preserved).
- **Switchable LoRA:** rank-32 adapters on attention qkv/o (196,608 parameters each) with
  `LoopMoE.set_lora(name)`; only the adapter needed by the route is active.
- **Custom tokenizer:** byte-level BPE, 8,192 tokens, trained from scratch (no external tokenizer).

---

## Dispatcher routing (winning components only)

| Route | Component | Mode |
|---|---|---|
| > 1024 tokens (long context, passkey, long RAG) | Tool model + gated passkey adapter, no LoRA | direct |
| Symbolic expressions / ordering puzzles / counting | Deterministic solvers (`tools/solvers.py`) | solver (0 VRAM, exact) |
| Code execution, knights, multi-hop arithmetic | Tool model + `run_py_multihop` LoRA | agent (RUN_PY sandbox) |
| `logic_mod` / `logic_bool` / `logic_truth` | Tool model + `calc_logic` LoRA | agent (CALC, ToT=4) |
| Search / knowledge / date / unit / lookup | Tool model, no LoRA | agent |
| Everything else (pure math/logic/english/instruct) | **Core** model | direct |

Discarded adapters (no held-out gain, removed from routing and local checkpoints):
`math2`, `mathcot`, `code2`, `code3` (and earlier `tdd_code`, `architect`, `gsm8k`, `mbpp_code`,
`hardneg`). Only `calc_logic` and `run_py_multihop` remain in the active tool checkpoint.

### Tools in the agent loop

`CALC` (arithmetic, `%`, `bool:`, `table:`) · `RUN_PY` (AST-whitelisted sandbox, subprocess
`python -I -S`, 6 s timeout, helpers `implies`, `iff`, `exact`, `solve_knights`; safe stdlib modules
`math, re, collections, heapq, itertools, bisect, cmath, operator, string, functools`) · `NOTE`
(scratchpad) · `WRITE_FILE`, `READ_SYMBOL`, `REPO_MAP`, `RUN_TESTS` (workspace tools) ·
`word_count`, `unit_convert`, `date`, `lookup` · `search_wiki`, `search_code`, `search_science`,
`search_books`, `search_general_qa`.

---

## Offline knowledge bases

| Group | Docs | Size | Content |
|---|---|---|---|
| wiki | 9,828,417 | 16.50 GB | Wikipedia EN/EL/Simple, WikiHow, Wikivoyage |
| code | 4,353,602 | 10.20 GB | StackOverflow, ArchWiki, man pages |
| science | 6,840,242 | 14.34 GB | FineWeb-Edu, Cosmopedia, arXiv, PubMed |
| books | 152,552 | 7.34 GB | Gutenberg, OpenStax, SEP, LibreTexts |
| general_qa | 1,218,682 | 1.31 GB | ELI5, StackExchange, Natural Questions |
| **Total** | **22,393,495** | **49.69 GB** | SQLite FTS5 + zstd docstore |

Retrieval: FTS5 top-10 → CPU cross-encoder reranker (`cross-encoder/ms-marco-TinyBERT-L-2-v2`,
4.39M params, 17.5 MB) → top-k snippets. `LOOPMOE_RERANK=0` disables reranking.

---

## Training pipeline (all local, RTX 3070 Ti 8GB)

| Stage | Details | Time |
|---|---|---|
| Pretrain | 150M tokens, 72.4M model (10 experts) | 103.6 min (~26k tok/s) |
| Continued pretraining | +390M tokens (100M + 290M runs on `pretrain_v2` 1.48B-token manifest), grad checkpointing, ~8.3k tok/s | 272 + 583 min |
| SFT replay recovery | 2 passes on the 500m base (16k replay + 6k targeted mix, lr 5e-5 then 2e-5) | 14.9 + 7.4 min |
| Expert-growth SFT | 5 curriculum stages, grow experts 2048→3072 one by one, ~7M tokens each | ~10 min/stage |
| GRPO | 2 rounds, selective experts 0–2 + routers | ~2.5 h/50 steps |
| LoRA adapters | rank 32, 196,608 params, ~1–5 min per adapter | minutes |
| Long adapter | gated rank 16, 300 steps | 8.5 min |

Final tool base: `checkpoints/s10_ntk_tools_la/step_0300.pt` (official 87.8%, search tools 20/20,
passkey 36/36). v1.0 active LoRA checkpoint: `s10_ntk_tools_la_lora_v3/latest.pt`.
Current (500m continued-pretraining) tool stack: `checkpoints/s10_ntk_500m_tools_la_lora_v3/latest.pt`
(search tools 19/20, passkey 32/36, calc_logic 43/45, run_py 30/30; Dispatcher official 343/360 = 95.3%).

---

## Repository layout

```
src/loopmoe/           model, config, tokenizer, agent, dispatcher, tools, knowledge, reranker,
                       sft, grpo, longctx, cli, portfolio_webui, ...
scripts/               training, evaluation, data generation, backup, chat.py, serve_ui.py
docs/                  BENCHMARKS.md (detailed tables & ablations), REFERENCES.md (sources & links)
tests/                 pytest suite (192 passed, 1 skipped)
data/                  tokenizer, lookup, SFT datasets (not committed)
checkpoints/           model checkpoints (not committed; backed up to D:\loopmoe_backup_2026-12-21)
reports_s10/           evaluation reports, logs, SUMMARY_final.md
start_chat.bat         Windows launcher for the CLI
start_ui.bat           Windows launcher for the Web UI
```

---

## Evaluation scripts

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\eval_dispatcher.py          # official 360 + search + logic + passkey + runpy
.\.venv\Scripts\python.exe scripts\eval_logic_calc.py --checkpoint checkpoints\s10_ntk_500m_tools_la_lora_v3\latest.pt --lora calc_logic --tot 4
.\.venv\Scripts\python.exe scripts\eval_runpy.py --checkpoint checkpoints\s10_ntk_500m_tools_la_lora_v3\latest.pt --lora run_py_multihop
.\.venv\Scripts\python.exe scripts\eval_search_tools.py --checkpoint checkpoints\s10_ntk_500m_tools_la_lora_v3\latest.pt --k 1
.\.venv\Scripts\python.exe scripts\eval_official_core.py --checkpoint checkpoints\s10_ntk_contpretrain_500m_sft2\latest.pt
.\.venv\Scripts\python.exe scripts\eval_gsm8k_core.py --n 200
.\.venv\Scripts\python.exe scripts\stress_eval.py --label after --gsm8k-n 40 --bbh-n 15 --mbpp-n 30
```

---

## Limits & negative results

Documented honestly because they define the model's real envelope:

- **GSM8K:** core 15/200 = 7.5%. Tool-routed math word problems were worse (1/40 vs 4/40);
  retrieval few-shot 0/40; self-consistency 1/21; ToT on `gsm8k` LoRA 2/40; synthetic multi-step
  CALC/RUN_PY LoRA (`math2`) 0/40 at 1/3 epoch; plain GSM8K-CoT LoRA (`mathcot`) 0/40. The 144M
  model learns the format but not the multi-step reasoning.
- **MBPP:** 0/30 with the standard prompt (description + first example test). Execution-guided
  best-of-N + error feedback 0/10; multi-line `code2` LoRA 0/10; single-line `code3` LoRA 0/10
  (maps function names to memorized patterns, wrong semantics). Function-name guessing was one
  earlier eval bug and was fixed.
- **BBH** is 100% because of deterministic symbolic solvers in the tool layer — not because the
  neural model reasons about it.
- **Static YaRN** context extension collapsed official accuracy to 1.1% → discarded; dynamic NTK
  and the gated long adapter were adopted instead.
- **GRPO rounds** (including hard-negative GRPO) did not improve held-out accuracy; best core
  remains GRPO1 step_0010 + dynamic NTK.
- **Prompt sensitivity:** adding NOTE/workspace tools to the tool prompt degraded `run_py_multihop`
  knights accuracy (12/12 → 3/12); the original training-time `TOOLS_BLOCK` was restored and
  knights returned to 12/12.
- **Next steps for GSM8K/MBPP** (outside current 144M/8GB): 3B pretrained sidecar/teacher (hybrid),
  350M width-scaled LoopMoE with more data, or cloud 1B pretraining.

---

## Credits & data

- LoopMoE architecture, tokenizer, training code, agent, dispatcher, solvers and tools: original
  work, no pretrained model weights.
- Reranker: `cross-encoder/ms-marco-TinyBERT-L-2-v2` (Hugging Face, CPU).
- Knowledge databases built from public datasets (Wikipedia, StackOverflow, arXiv, PubMed,
  Gutenberg, OpenStax, FineWeb-Edu, Cosmopedia, ELI5, StackExchange, Natural Questions and others);
  raw corpora archived on `D:\knowledge_raw`.
- Full experiment log: `reports_s10/SUMMARY_final.md`.
- Detailed source links for every library, reranker model and knowledge/benchmark dataset:
  [`docs/REFERENCES.md`](docs/REFERENCES.md).

---

## License

MIT — see [LICENSE](LICENSE). You are free to use, copy, modify, merge, publish,
distribute, sublicense and sell copies of this software; the knowledge-base
datasets and the TinyBERT reranker keep their original upstream licenses.
