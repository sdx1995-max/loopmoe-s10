# References — libraries, models & datasets

LoopMoE s10 itself (architecture, tokenizer, training code, agent, dispatcher, solvers, tools) was
built from scratch and uses **no pretrained model weights**. The following external software,
model and public datasets were used for the reranker, knowledge bases and benchmark evaluation.
Each item keeps its upstream license; check the linked page before redistributing derived data.

---

## 1. Software libraries

| Library | Version | Use | Link |
|---|---|---|---|
| Python | 3.12.9 | runtime | https://www.python.org/ |
| PyTorch | 2.9.1+cu128 (CUDA 12.8) | model, training, inference | https://pytorch.org/ |
| Transformers | 5.27.1 | CPU reranker only (`AutoTokenizer`, `AutoModelForSequenceClassification`) | https://github.com/huggingface/transformers |
| NumPy | 2.5.5 | numerics | https://numpy.org/ |
| PyArrow | 26.0.1 | parquet dataset loading (GSM8K, MBPP, BBH, corpora) | https://arrow.apache.org/ |
| pytest | 9.2.0 | test suite | https://pytest.org/ |

The LoopMoE tokenizer (byte-level BPE, 8,192 tokens) is trained from scratch with the code in
`scripts/train_tokenizer.py`; no external tokenizer weights are used.

---

## 2. Reranker model (CPU)

| Model | Params / size | License | Link |
|---|---|---|---|
| `cross-encoder/ms-marco-TinyBERT-L-2-v2` | 4.39M / 17.5 MB | Apache-2.0 | https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2 |

Integrated in `src/loopmoe/reranker.py` and `knowledge.search_db` (FTS5 top-10 → rerank → top-k).
Set `LOOPMOE_RERANK=0` to disable.

---

## 3. Knowledge-base datasets (Hugging Face)

Downloaded with `scripts/knowledge/plan.py` + `download.py` / `download_hf.py`, built into 5
offline SQLite+FTS5 databases (`F:\knowledge\db`, 22,393,495 docs / 49.69 GB; raw corpora archived
on `D:\knowledge_raw`).

### wiki (9,828,417 docs, 16.50 GB)

| Dataset | Subset | Link |
|---|---|---|
| `wikimedia/wikipedia` | `20231101.en`, `20231101.el`, `20231101.simple` | https://huggingface.co/datasets/wikimedia/wikipedia |
| `bigscience-data/roots_en_wikivoyage` | `data` | https://huggingface.co/datasets/bigscience-data/roots_en_wikivoyage |
| `HuggingFaceTB/cosmopedia` | `data/wikihow` | https://huggingface.co/datasets/HuggingFaceTB/cosmopedia |
| `tasksource/goal-step-wikihow` | goal/step files | https://huggingface.co/datasets/tasksource/goal-step-wikihow |

### code (4,353,602 docs, 10.20 GB)

| Dataset | Subset | Link |
|---|---|---|
| `bigcode/stackoverflow-clean` | 30 files | https://huggingface.co/datasets/bigcode/stackoverflow-clean |
| `hannah-eee/arch-wiki-docs` | jsonl | https://huggingface.co/datasets/hannah-eee/arch-wiki-docs |
| `dougiefresh/manpages` | `train.jsonl` | https://huggingface.co/datasets/dougiefresh/manpages |

### science (6,840,242 docs, 14.34 GB)

| Dataset | Subset | Link |
|---|---|---|
| `HuggingFaceFW/fineweb-edu` | `sample/10BT` (3 files) | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| `HuggingFaceTB/cosmopedia` | `data/auto_math_text`, `khanacademy`, `openstax`, `stanford` | https://huggingface.co/datasets/HuggingFaceTB/cosmopedia |
| `common-pile/arxiv_abstracts_filtered` | all | https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered |
| `slinusc/PubMedAbstractsSubset` | 12 jsonl files | https://huggingface.co/datasets/slinusc/PubMedAbstractsSubset |

### books (152,552 docs, 7.34 GB)

| Dataset | Link |
|---|---|
| `sedthh/gutenberg_english` | https://huggingface.co/datasets/sedthh/gutenberg_english |
| `crumb/openstax-text` | https://huggingface.co/datasets/crumb/openstax-text |
| `HuggingFaceTB/openstax_paragraphs` | https://huggingface.co/datasets/HuggingFaceTB/openstax_paragraphs |
| `dmarx/stanford-encyclopedia-of-philosophy_dec23` | https://huggingface.co/datasets/dmarx/stanford-encyclopedia-of-philosophy_dec23 |
| `common-pile/libretexts_filtered` | https://huggingface.co/datasets/common-pile/libretexts_filtered |
| `common-pile/libretexts` | https://huggingface.co/datasets/common-pile/libretexts |

### general_qa (1,218,682 docs, 1.31 GB)

| Dataset | Subset | Link |
|---|---|---|
| `sentence-transformers/eli5` | `pair` | https://huggingface.co/datasets/sentence-transformers/eli5 |
| `lighteval/natural_questions_clean` | `data` | https://huggingface.co/datasets/lighteval/natural_questions_clean |
| `mlfoundations-dev/stackexchange_{history,cooking,physics,math,money,law,english,scifi}` | `data` | https://huggingface.co/datasets/mlfoundations-dev/stackexchange_history (and the other sites) |

*Attempted but gated/unavailable during the build: `nampdn-ai/devdocs.io` (401), `bigcode/the-stack-smol` (401).*

---

## 4. Benchmark datasets (evaluation & SFT)

| Benchmark | Dataset | Splits used | Link |
|---|---|---|---|
| GSM8K | `openai/gsm8k` (`main`) | train (7,473; SFT), test (1,319; eval subsets) | https://huggingface.co/datasets/openai/gsm8k |
| MBPP | `google-research-datasets/mbpp` | full + sanitized train/validation/prompt/test | https://huggingface.co/datasets/google-research-datasets/mbpp |
| BBH | `lukaemon/bbh` | 4 tasks: `boolean_expressions`, `object_counting`, `multistep_arithmetic_two`, `logical_deduction_three_objects` (250 rows each) | https://huggingface.co/datasets/lukaemon/bbh |

The official synthetic 360-task benchmark, logic/knights/multi-hop tasks and stress subsets are
generated locally by `src/loopmoe/synthetic/` and `scripts/stress_eval.py`.

---

## 5. Project license

The LoopMoE s10 code and model checkpoints in this repository are released under the **MIT
License** (see [LICENSE](../LICENSE)). Upstream datasets and the TinyBERT reranker remain under
their own licenses; the knowledge databases themselves are not redistributed in this repository.
