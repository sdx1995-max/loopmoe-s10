import re
from pathlib import Path

import pytest
import torch

from loopmoe.agent import (
    Agent,
    AgentConfig,
    AnswerGrammar,
    FSMProcessor,
    ToolCallGrammar,
    _extract_arith,
    detect_tool_intent,
    parse_tool_call_text,
    score_candidate,
)
from loopmoe.config import ModelConfig
from loopmoe.model import LoopMoE
from loopmoe.tokenizer import BPETokenizer
from loopmoe.tools import call_tool

ROOT = Path(__file__).resolve().parents[1]
TOK_PATH = ROOT / "data" / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    if not TOK_PATH.exists():
        pytest.skip("trained tokenizer not available")
    return BPETokenizer.load(TOK_PATH)


@pytest.fixture(scope="module")
def tiny_vocab():
    return ModelConfig(
        vocab_size=8192, d_model=32, n_heads=4, n_layers_per_loop=1, n_loops=2,
        d_ff=32, n_experts=4, top_k=2, n_shared=1, max_seq_len=256,
        grad_checkpoint=False,
    )


def _pieces(tok):
    return [b.decode("utf-8", errors="replace") for b in tok.token_bytes]


# ------------------------------------------------------------------ grammars
def test_answer_grammar_numeric_and_text(tokenizer):
    g = AnswerGrammar()
    pieces = _pieces(tokenizer)
    eos = tokenizer.eos_id

    # free text before any marker -> unrestricted
    assert g.allowed_ids("Let me think about it", pieces, eos) is None
    assert g.allowed_ids("", pieces, eos) is None

    # numeric marker with no value: only numeric pieces; newline/eos not allowed yet
    allowed = g.allowed_ids("Some reasoning\n#### ", pieces, eos)
    assert allowed is not None
    aset = set(allowed)
    assert eos not in aset
    for i in allowed:
        assert all(ch in "0123456789+-.,/ ()" for ch in pieces[i]), pieces[i]

    # numeric value: newline and eos allowed, letters banned
    allowed2 = set(g.allowed_ids("Some reasoning\n#### 42", pieces, eos))
    assert eos in allowed2
    assert tokenizer.encode("\n")[0] in allowed2
    assert tokenizer.encode(" the")[0] not in allowed2 or all(
        ch in "0123456789+-.,/ ()" for ch in pieces[tokenizer.encode(" the")[0]]
    )
    word_id = next(i for i, p in enumerate(pieces) if re.search(r"[A-Za-z]", p))
    assert word_id not in allowed2

    # after the value is terminated by newline -> free again
    assert g.allowed_ids("#### 42\n", pieces, eos) is None

    # text marker: single line text, newline allowed only when value non-empty
    allowed3 = set(g.allowed_ids("Answer: ", pieces, eos))
    assert eos in allowed3
    assert tokenizer.encode("\n")[0] not in allowed3
    allowed4 = set(g.allowed_ids("Answer: positive", pieces, eos))
    assert tokenizer.encode("\n")[0] in allowed4 and eos in allowed4


def test_tool_call_grammar_and_processor(tokenizer):
    g = ToolCallGrammar()
    assert g._valid_prefix("T") and g._valid_prefix("TOOL: ") and g._valid_prefix("TOOL: CA")
    assert not g._valid_prefix("X")
    assert not g._valid_prefix("TOOL: X")
    assert g._valid_prefix("TOOL: CALC(") and g._valid_prefix("TOOL: CALC((3 + 4) * 2)")
    assert g._complete("TOOL: CALC((3 + 4) * 2)")
    assert g._complete("TOOL: CALC(1)\n")
    assert not g._complete("TOOL: CALC(1")
    assert not g._valid_prefix("TOOL: CALC(1)\nX")
    assert not g._valid_prefix("TOOL: NOPE(1)")
    # every tool name is reachable
    for name in ("CALC", "word_count", "unit_convert", "date", "lookup"):
        assert g._complete(f"TOOL: {name}(x)")

    proc = FSMProcessor(tokenizer, g)
    pieces = proc.pieces
    V = tokenizer.total_vocab_size if hasattr(tokenizer, "total_vocab_size") else 8192
    logits = torch.zeros((1, V))
    # at the start only tokens that can begin "TOOL: ..." are allowed
    masked = proc(logits.clone(), [[]])
    allowed = torch.isfinite(masked[0]).nonzero().flatten().tolist()
    assert allowed, "grammar must allow some tokens at the start"
    assert all(g._valid_prefix(pieces[i]) for i in allowed)
    assert tokenizer.encode("Hello")[0] not in allowed

    # Drive the processor along a valid tool call: "TOOL: CALC(1+2)" split into pieces
    text_ids = []
    target_pieces = ["TOOL", ": ", "CA", "LC", "(1", "+2", ")"]
    for tp in target_pieces:
        # find a vocab piece equal to tp (or fall back to encoding)
        matches = [i for i, p in enumerate(pieces) if p == tp]
        if not matches:
            ids_enc = tokenizer.encode(tp)
            for tid in ids_enc:
                assert g._valid_prefix(tokenizer.decode(text_ids + [tid]))
                text_ids.append(tid)
        else:
            tid = matches[0]
            assert g._valid_prefix(tokenizer.decode(text_ids + [tid])), (tp, tokenizer.decode(text_ids + [tid]))
            text_ids.append(tid)
    assert g._complete(tokenizer.decode(text_ids))
    masked_end = proc(logits.clone(), [text_ids])
    assert torch.isfinite(masked_end[0, tokenizer.eos_id])

    # AnswerGrammar through generate_batch keeps numeric-answer suffix clean
    ag = AnswerGrammar()
    assert ag.name == "answer" and g.name == "tool_call"


def test_extract_arith_and_detect_tool_intent(tokenizer):
    assert _extract_arith("Compute 12 + 7.") == "12 + 7"
    assert _extract_arith("What is (3 + 4) * 2?") == "(3 + 4) * 2"
    assert _extract_arith("What is 100 - 25?") == "100 - 25"
    # typographic operators from the math generators (× ÷ −) are normalised
    assert _extract_arith("Evaluate 17 + 4 × 5.") == "17 + 4 * 5"
    assert _extract_arith("Evaluate (12 + 7) × 3 - 4.") == "(12 + 7) * 3 - 4"
    assert _extract_arith("Compute 18 ÷ 6. Show the long division step by step.") == "18 / 6"
    assert _extract_arith("Compute 7 × 4. Show your work step by step.") == "7 * 4"
    assert detect_tool_intent("Compute 7 × 4. Show your work step by step.") == ("CALC", "7 * 4")
    assert detect_tool_intent("Evaluate 16 + 9 × 9.") == ("CALC", "16 + 9 * 9")
    assert detect_tool_intent("Compute 18 ÷ 6. Show the long division step by step.") == ("CALC", "18 / 6")
    assert detect_tool_intent("Compute 87 - 86. Show each column step by step.") == ("CALC", "87 - 86")
    assert _extract_arith("Write a C program that adds two numbers.") is None
    assert _extract_arith("How many days between 2020-01-01 and 2020-01-05?") is None

    assert detect_tool_intent("Compute 12 + 7.") == ("CALC", "12 + 7")
    assert detect_tool_intent("What is 9 * (3 + 2)?") == ("CALC", "9 * (3 + 2)")
    assert detect_tool_intent('Count the words in this sentence: "the quick brown fox"') == (
        "word_count", "the quick brown fox")
    assert detect_tool_intent("Convert 10 km to mi.") == ("unit_convert", "10 km mi")
    assert detect_tool_intent("What weekday is 2024-02-29?") == ("date", "2024-02-29")
    assert detect_tool_intent("How many days are between 2020-01-01 and 2020-01-11?") == (
        "date", "2020-01-01, 2020-01-11")
    assert detect_tool_intent("What is the speed of light?") == ("lookup", "speed of light")
    assert detect_tool_intent("Look up boiling point of water.") == ("lookup", "boiling point of water")
    assert detect_tool_intent("Write a short story about a brave mouse.") is None
    assert detect_tool_intent("Is the sentiment of this sentence positive or negative? \"I love it.\"") is None


def test_parse_tool_call_and_scoring():
    parsed = parse_tool_call_text("TOOL: CALC((3 + 4) * 2)")
    assert parsed == ("CALC", "(3 + 4) * 2", "TOOL: CALC((3 + 4) * 2)")
    assert parse_tool_call_text("TOOL: NOPE(1)") is None
    assert parse_tool_call_text("TOOL: CALC(1)\n#### 1") is None
    assert parse_tool_call_text("The answer is 5.") is None
    good = "We add them.\n#### 19"
    bad = "I am not sure."
    assert score_candidate(good, "19") > score_candidate(bad, "19")
    assert score_candidate("Blah #### 4", "19") < score_candidate("x\n#### 19", "19")


# -------------------------------------------------------------------- agent
def test_fsm_logits_processor_masks_banned_tokens(tokenizer):
    proc = FSMProcessor(tokenizer, ToolCallGrammar())
    V = tokenizer.total_vocab_size if hasattr(tokenizer, "total_vocab_size") else 8192
    logits = torch.arange(V, dtype=torch.float32).unsqueeze(0) * 0.01
    out = proc(logits.clone(), [tokenizer.encode("TOOL: CALC(1 + 2)")])
    # a random disallowed token: decode a token whose piece would break the line
    banned = next(
        i for i, p in enumerate(proc.pieces)
        if p and not proc.grammar._valid_prefix("TOOL: CALC(1 + 2)" + p)
    )
    assert torch.isneginf(out[0, banned])
    assert torch.isfinite(out[0, tokenizer.eos_id])


def test_agent_run_planned_tool_and_modes(tokenizer, tiny_vocab):
    torch.manual_seed(0)
    model = LoopMoE(tiny_vocab)
    agent = Agent(model, tokenizer, AgentConfig(max_new_tokens=10, tool_max_new_tokens=24, guided=True))
    trace = agent.run("Compute 12 + 7.")
    assert trace["loops"] == 2 and trace["guided"] is True
    assert trace["planned"] == {"tool": "CALC", "arg": "12 + 7"}
    assert len(trace["tool_calls"]) == 1
    tc = trace["tool_calls"][0]
    assert tc["tool"] == "CALC" and tc["observation"] == call_tool("CALC", "12 + 7") == "19"
    assert trace["answer"] == "19"
    assert isinstance(trace["observation_override"], bool)
    assert agent.stats["tool_calls"] == 1 and agent.stats["guided_turns"] >= 1
    # JSON serialisable trace for dashboard logging
    import json
    json.dumps(trace)

    # no-tools agent does not call tools even with guided output
    agent2 = Agent(model, tokenizer, AgentConfig(use_tools=False, guided=False, max_new_tokens=6))
    tr2 = agent2.run("Compute 12 + 7.")
    assert tr2["tool_calls"] == []
    assert agent2.stats["tool_calls"] == 0

    # best-of-N selects one candidate and records verification
    agent3 = Agent(model, tokenizer, AgentConfig(use_tools=False, guided=False, max_new_tokens=6,
                                                  best_of_n=2))
    tr3 = agent3.run("What is 2 + 2?")
    assert len(tr3["candidates"]) == 2 and "picked_score" in tr3["best_of_n"]
    assert agent3.stats["verifications"] == 2

    # self-consistency majority vote
    agent4 = Agent(model, tokenizer, AgentConfig(use_tools=False, guided=False, max_new_tokens=6,
                                                  self_consistency=3))
    tr4 = agent4.run("What is 2 + 2?")
    assert tr4["vote"]["k"] == 3 and len(tr4["vote"]["answers"]) == 3
    assert agent4.stats["votes"] == 1


def test_routing_stats(tokenizer, tiny_vocab):
    torch.manual_seed(1)
    model = LoopMoE(tiny_vocab)
    model.eval()
    model.reset_routing_stats()
    model.set_routing_stats(True)
    ids = torch.randint(0, 128, (2, 7))
    with torch.no_grad():
        model.forward(ids, labels=ids)  # labels -> loss uses grad? collect only when no_grad
    stats = model.routing_stats()
    assert stats["n_experts"] == 4 and stats["top_k"] == 2 and stats["n_loops"] == 2
    assert set(stats["blocks"].keys()) == {"block0"}
    per_loop = stats["blocks"]["block0"]["per_loop"]
    # one (loop, block) per loop; tokens 2*7 per call; counts sum to tokens*top_k
    assert sum(v["tokens"] for v in per_loop.values()) == 2 * 2 * 7
    for v in per_loop.values():
        assert sum(v["counts"]) == v["tokens"] * 2
        assert abs(sum(v["share"]) - 1.0) < 1e-6
        assert abs(sum(v["gate_share"]) - 1.0) < 1e-6
    model.set_routing_stats(False)
    assert model.routing_stats()["overall"]["tokens"] == 0
