import json
import re
from pathlib import Path

import pytest
import torch

from loopmoe import sft
from loopmoe.checkpoint import load_model
from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE
from loopmoe.sft import (
    PLAIN_TEMPLATE,
    TOOL_TEMPLATE,
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    encode_example,
    prompt_text,
)
from loopmoe.tools import call_tool


class WordTok:
    """Tiny deterministic word-level tokenizer for CPU tests."""

    def __init__(self, vocab_size=128):
        self.vocab_size = vocab_size - 3
        self.total_vocab_size = vocab_size
        self.pad_id = 0
        self.eos_id = vocab_size - 1
        self.bos_id = vocab_size - 2
        self._ids = {}

    def _tok(self, word):
        if word not in self._ids:
            self._ids[word] = len(self._ids) % (self.vocab_size - 1) + 1
        return self._ids[word]

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self._tok(w) for w in text.split()]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=False):
        return " ".join(str(i) for i in ids)


def test_prompt_templates_and_encode():
    plain = prompt_text("Say hi.")
    assert plain == PLAIN_TEMPLATE.format(instruction="Say hi.")
    assert plain.endswith("### Response:\n")
    tools = prompt_text("Compute 2+2.", prompt_kind="tools")
    assert tools == TOOL_TEMPLATE.format(instruction="Compute 2+2.")
    assert "Tools:" in tools and "### Response:\n" in tools
    ctx = prompt_text("Compute 2+2.", prompt_kind="tools", context="TOOL: CALC(2+2)\nOBSERVATION: 4")
    assert ctx.endswith("TOOL: CALC(2+2)\nOBSERVATION: 4\n")

    tok = WordTok()
    ex = {
        "instruction": "Add 1 and 2.",
        "response": "#### 3",
        "prompt_kind": "plain",
        "context": "",
    }
    p, r = encode_example(tok, ex)
    assert len(p) == len(prompt_text("Add 1 and 2.").split())
    assert r[-1] == tok.eos_id and len(r) == len("#### 3".split()) + 1


def test_tool_examples_format_and_observations():
    examples = sft.make_tool_examples(80, seed=11)
    assert len(examples) > 80
    tools_seen = set()
    pairs = {}
    for ex in examples:
        assert ex["prompt_kind"] == "tools"
        assert ex["instruction"] and "\n" not in ex["instruction"]
        if ex["source"] == "tool_call":
            assert ex["context"] == ""
            m = re.match(r"^TOOL: (\w+)\((.*)\)$", ex["response"])
            assert m, ex["response"]
            tool, arg = m.group(1), m.group(2)
            tools_seen.add(tool)
            expected = call_tool(tool, arg)
            assert not expected.startswith("ERROR"), (tool, arg, expected)
            pairs.setdefault((ex["instruction"], ex["response"]), []).append(expected)
        else:
            assert ex["source"] == "tool_answer"
            m = re.match(r"^TOOL: (\w+)\((.*)\)\nOBSERVATION: (.*)$", ex["context"], re.S)
            assert m, ex["context"]
            tool, arg, obs = m.group(1), m.group(2), m.group(3)
            tools_seen.add(tool)
            assert call_tool(tool, arg) == obs
            assert obs in ex["response"]
            assert "####" in ex["response"] or ex["response"].startswith("Answer:")
    assert {"CALC", "word_count", "unit_convert", "date", "lookup"} <= tools_seen


def test_gsm8k_cleaning_and_loader(tmp_path):
    raw = "Natalia sold 48/2 = <<48/2=24>>24 clips.\nThen 48+24 = 72.\n#### 72"
    cleaned = sft.clean_gsm8k_answer(raw)
    assert "<<" not in cleaned and "72" in cleaned and cleaned.endswith("#### 72")
    exs = sft.examples_from_gsm8k_pairs([("Q1?", raw), ("Q2?", "Only text 5")])
    assert exs[0]["category"] == "gsm8k" and exs[0]["response"].endswith("#### 72")
    assert exs[1]["response"].endswith("#### 5")
    jl = tmp_path / "g.jsonl"
    jl.write_text(
        json.dumps({"question": "What is 2+2?", "answer": "2+2=4\n#### 4"}) + "\n", encoding="utf-8"
    )
    pairs = sft.load_gsm8k_pairs(jl)
    assert pairs == [("What is 2+2?", "2+2=4\n#### 4")]


def _tiny_examples(n=12):
    out = []
    for i in range(n):
        out.append(
            {
                "instruction": f"Add {i} and {i + 1}.",
                "prompt_kind": "plain",
                "context": "",
                "response": f"#### {2 * i + 1}",
                "category": "math_add",
                "domain": "math",
                "source": "test",
            }
        )
    return out


def test_dataset_collate_masks_and_batches():
    tok = WordTok()
    raw = _tiny_examples(12)
    raw.append(
        {
            "instruction": " ".join(["word"] * 60),
            "prompt_kind": "plain",
            "context": "",
            "response": "too long",
            "category": "x",
            "domain": "x",
            "source": "x",
        }
    )
    items, stats = sft.tokenize_examples(tok, raw, max_seq_len=32, verbose=False)
    assert stats["kept"] == 12 and stats["dropped_too_long"] == 1
    ds = SFTDataset(items, pad_id=tok.pad_id)
    x, y, actual, supervised = ds.collate([0, 1, 2], device=None)
    assert x.shape == y.shape and x.shape[0] == 3
    for row, idx in enumerate([0, 1, 2]):
        it = items[idx]
        p, r = it["prompt_ids"], it["response_ids"]
        n = len(p) + len(r) - 1
        assert x.shape[1] >= n
        expected_x = p + r[:-1]
        expected_y = [-100] * (len(p) - 1) + r
        assert x[row, :n].tolist() == expected_x
        assert y[row, :n].tolist() == expected_y
        assert (y[row, n:] == -100).all()
        # every supervised label matches the next input token
        for j in range(n - 1):
            if y[row, j].item() != -100:
                assert y[row, j].item() == x[row, j + 1].item()
    assert actual == sum(len(items[i]["prompt_ids"]) + len(items[i]["response_ids"]) - 1 for i in [0, 1, 2])
    assert supervised == sum(len(items[i]["response_ids"]) for i in [0, 1, 2])

    batches = ds.make_epoch_batches(max_tokens=40, max_batch=4, seed=3)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(12))
    for b in batches:
        L = max(ds.lengths[i] for i in b)
        assert L * len(b) <= 40 and len(b) <= 4


def _tiny_cfg():
    return SFTConfig(
        epochs=1,
        max_tokens_per_batch=24,
        max_batch=2,
        grad_accum=2,
        lr=1e-3,
        ema_decay=0.5,
        log_every_steps=1,
        ckpt_every_steps=2,
        keep_checkpoints=1,
        seed=5,
        use_autocast=False,
    )


def _tiny_model():
    cfg = ModelConfig.tiny_for_tests()
    torch.manual_seed(0)
    return LoopMoE(cfg)


def _build(tmp_path, max_steps=None):
    tok = WordTok()
    raw = _tiny_examples(16)
    raw.append(
        {
            "instruction": "Compute 7 + 8.",
            "prompt_kind": "tools",
            "context": "TOOL: CALC(7 + 8)\nOBSERVATION: 15",
            "response": "#### 15",
            "category": "tool_CALC_answer",
            "domain": "instruct",
            "source": "test_tool",
        }
    )
    items, _ = sft.tokenize_examples(tok, raw, max_seq_len=32, verbose=False)
    ds = SFTDataset(items, pad_id=tok.pad_id)
    return SFTTrainer(
        _tiny_model(),
        ds,
        _tiny_cfg(),
        ckpt_dir=tmp_path / "ckpt",
        reports_dir=tmp_path / "reports",
        device="cpu",
    )


def test_sft_trainer_smoke_checkpoint_and_resume(tmp_path):
    tr = _build(tmp_path)
    assert tr.steps_per_epoch >= 3
    init = {k: v.clone() for k, v in tr.model.state_dict().items()}
    tr.train(max_steps=1)
    assert tr.step == 1 and tr.examples_seen > 0
    latest = tmp_path / "ckpt" / "latest.pt"
    assert latest.exists()
    lines = [json.loads(l) for l in (tmp_path / "reports" / "sft_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1 and all(torch.isfinite(torch.tensor(r["loss"])) for r in lines)
    assert any(not torch.equal(init[k], tr.model.state_dict()[k]) for k in init)
    state = torch.load(latest, map_location="cpu", weights_only=False)
    assert state["kind"] == "sft" and state["step"] == 1 and state["epoch"] == 0
    assert state["step_in_epoch"] == 1 and state["ema"] is not None

    # reload through checkpoint.load_model
    model2, st2 = load_model(latest, device="cpu", use_ema=False)
    for k, v in tr.model.state_dict().items():
        assert torch.equal(v, model2.state_dict()[k])
    model3, _ = load_model(latest, device="cpu", use_ema=True)
    assert any(not torch.equal(tr.model.state_dict()[k], model3.state_dict()[k]) for k in init)

    # resume: fresh trainer with same data/cfg, load checkpoint, finish 4 steps total
    tr2 = _build(tmp_path)
    assert tr2.step == 0 and tr2.tokens_seen == 0
    tr2.load_checkpoint(latest)
    assert tr2.step == 1 and tr2.epoch == 0 and tr2.step_in_epoch == 1
    tr2.train(max_steps=4)
    assert tr2.step == 4
