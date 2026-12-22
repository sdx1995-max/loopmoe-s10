"""Tests for NOTE scratchpad injection and Tree-of-Thoughts execution voting."""
from pathlib import Path
from types import SimpleNamespace

import torch

from loopmoe.agent import Agent, AgentConfig
from loopmoe.tokenizer import BPETokenizer
from loopmoe.tools import notes as note_store

ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    def __init__(self, tok, responses):
        self.tok = tok
        self.responses = list(responses)
        self.prompts = []
        self.temps = []
        self.cfg = SimpleNamespace(n_loops=1, max_seq_len=1024)

    def parameters(self):
        return iter([torch.zeros(1)])

    def generate_batch(self, ids, attention_mask=None, max_new_tokens=32, eos_id=None, pad_id=0,
                       temperature=0.0, top_k=None, top_p=1.0, generator=None, logits_processor=None):
        self.prompts.append(self.tok.decode(ids[0].tolist()))
        self.temps.append(temperature)
        text = self.responses.pop(0) if self.responses else "#### 0"
        toks = self.tok.encode(text)
        if eos_id is not None:
            toks = toks + [int(eos_id)]
        toks = toks[:max_new_tokens]
        out = torch.tensor([toks], dtype=torch.long)
        mask = torch.ones((1, len(toks)), dtype=torch.bool)
        return out, mask


def _tok():
    return BPETokenizer.load(str(ROOT / "data" / "tokenizer.json"))


def test_note_tool_and_injection():
    tok = _tok()
    note_store.clear()
    assert note_store.note_tool("x_val, 42") == "Noted x_val = 42"
    assert "x_val=42" in note_store.format_notes()
    note_store.clear()
    assert note_store.format_notes() == ""
    note_store.clear()
    model = FakeModel(tok, ["TOOL: NOTE(x_val, 42)", "Answer: 42"])
    cfg = AgentConfig(use_tools=True, guided=True, max_new_tokens=48, temperature=0.0)
    tr = Agent(model, tok, cfg).run("Remember the value 42 as x_val.")
    assert tr["tool_calls"] and tr["tool_calls"][0]["tool"] == "NOTE"
    assert "x_val = 42" in tr["tool_calls"][0]["observation"]
    assert len(model.prompts) == 2 and "[VERIFIED NOTES:" in model.prompts[1]
    assert "x_val=42" in model.prompts[1]
    assert tr["answer"] == "42"


def test_auto_note_from_tool_observation():
    tok = _tok()
    model = FakeModel(tok, ["TOOL: RUN_PY(print(6*7))", "Answer: 42"])
    cfg = AgentConfig(use_tools=True, guided=True, max_new_tokens=48, temperature=0.0)
    tr = Agent(model, tok, cfg).run("Compute 6*7 with python.")
    assert tr["tool_calls"][0]["tool"] == "RUN_PY" and tr["tool_calls"][0]["observation"] == "42"
    assert "[VERIFIED NOTES:" in model.prompts[1] and "run_py=42" in model.prompts[1]
    assert tr["answer"] == "42"


def test_tot_majority_vote_tool_observation():
    tok = _tok()
    model = FakeModel(tok, ["TOOL: CALC(2 + 2)", "TOOL: CALC(2 + 3)", "TOOL: CALC(1 + 3)", "#### 4"])
    cfg = AgentConfig(use_tools=True, guided=True, max_new_tokens=48, temperature=0.0, tot_samples=3, tot_temperature=0.7)
    tr = Agent(model, tok, cfg).run("Solve the little puzzle: two plus two.")
    assert tr["tot"]["valid_tool_calls"] == 3
    assert tr["tot"]["vote"]["value"] == "4" and tr["tot"]["vote"]["votes"] == 2
    assert tr["tool_calls"][0]["source"] == "tot"
    assert tr["answer"] == "4"
    # first 3 generations were sampled at tot_temperature
    assert model.temps[:3] == [0.7, 0.7, 0.7]


def test_tot_drops_error_candidates():
    tok = _tok()
    model = FakeModel(tok, ["TOOL: CALC(1 / 0)", "TOOL: CALC(6 * 7)", "TOOL: CALC(6 * 7)", "#### 42"])
    cfg = AgentConfig(use_tools=True, guided=True, max_new_tokens=48, temperature=0.0, tot_samples=3)
    tr = Agent(model, tok, cfg).run("Multiply six by seven for me.")
    assert tr["tot"]["valid_tool_calls"] == 2
    assert tr["tot"]["vote"]["value"] == "42"
    assert tr["answer"] == "42"
