"""Lightweight rule-based dispatcher between the core reasoning model and the
tool/LoRA specialist, so each request is served by the checkpoint best at it.

Routing rules (in priority order):
  1. long context (>1024 tokens)            -> tool model, lora=None, direct
     (the gated long adapter handles passkey / long-RAG retrieval)
  2. code execution / RUN_PY requests       -> tool model, lora="run_py_multihop", agent
  3. logic_mod / logic_bool / logic_truth   -> tool model, lora="calc_logic", agent
     (routed to CALC % / bool: / table:)
  4. knowledge / search / date / unit / word-count / lookup / explicit search_*
                                             -> tool model, lora=None, agent
  5. everything else (pure reasoning)       -> core model (92.2%), direct
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORE = ROOT / "checkpoints" / "s10_ntk_contpretrain_500m_sft2" / "latest.pt"
DEFAULT_TOOL = ROOT / "checkpoints" / "s10_ntk_500m_tools_la_lora_v3" / "latest.pt"

_RE_LOGIC_MOD = re.compile(r"remainder when \d+ is divided by \d+|what is \d+\s*mod\s*\d+", re.I)
_RE_LOGIC_BOOL = re.compile(r"evaluate the boolean expression", re.I)
_RE_LOGIC_TRUTH = re.compile(r"make a truth table", re.I)
_RE_KNIGHTS = re.compile(r"knights always tell the truth and knaves always lie", re.I)
_RE_BBH_BOOL = re.compile(r"\b(?:True|False)\b.*\b(?:and|or|not)\b.*\bis\s*$", re.I)
_RE_ARITH_EQ = re.compile(r"^[\s\d+\-*/%().]+=\s*$")
_RE_LOGICAL_DED = re.compile(r"describe a set of (?:three|five|seven) objects arranged in a fixed order", re.I)
_RE_MULTIHOP = re.compile(
    r"\bsum of squares from 1 to \d+|\bproduct of all integers from 1 to \d+|"
    r"\bhow many integers from 1 to \d+ are divisible by \d+", re.I)
_RE_RUNPY = re.compile(r"\bRUN_PY\s*\(|output of this python|python program|run the code|execute (?:this|the) (?:python )?code", re.I)
_RE_SEARCH_EXPLICIT = re.compile(r"\bsearch_(?:wiki|code|science|books|general_qa)\s*\(", re.I)
_RE_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_RE_UNIT = re.compile(r"\bconvert\s+-?\d+(?:\.\d+)?\s*[A-Za-z°]+\s+(?:to|into)\s+[A-Za-z°]+", re.I)
_RE_LOOKUP = re.compile(r"\b(lookup|look up)\s*\(", re.I)
_KNOWLEDGE_KW = re.compile(
    r"\b(wikipedia|wiki|wikihow|wikivoyage|search (?:the )?(?:web|code|books|science|general)|"
    r"stack\s*overflow|stackoverflow|archwiki|man page|gutenberg|openstax|pubmed|arxiv|fineweb|cosmopedia|"
    r"general qa|general q&a|q&a|eli5|population of|capital of|tell me about|"
    r"find (?:books?|papers?|scientific papers?|information)|which book|what does (?:science|wikipedia) say|"
    r"knowledge base|scientific papers?)\b",
    re.I,
)


@dataclass
class RouteDecision:
    model_key: str      # "core" | "tool"
    lora: Optional[str] # None | "calc_logic" | "run_py_multihop"
    mode: str           # "direct" | "agent" | "solver"
    reason: str


def route_instruction(instruction: str, tokenizer=None, max_ctx: int = 1024) -> RouteDecision:
    s = " ".join(str(instruction or "").split())
    low = s.lower()
    # 1) long context
    if tokenizer is not None:
        try:
            if len(tokenizer.encode(str(instruction))) > max_ctx:
                return RouteDecision("tool", None, "direct", "long_context")
        except Exception:
            pass
    elif len(s) > 3200:
        return RouteDecision("tool", None, "direct", "long_context")
    # 1b) deterministic symbolic solvers (expressions, ordering puzzles, counting)
    from .tools.solvers import detect_symbolic
    sym = detect_symbolic(instruction)
    if sym is not None:
        return RouteDecision("tool", None, "solver", sym)
    # 3) code execution / knights / multi-hop -> run_py_multihop LoRA
    if (_RE_RUNPY.search(s) or _RE_KNIGHTS.search(s) or _RE_MULTIHOP.search(s)
            or _RE_BBH_BOOL.search(s) or (_RE_ARITH_EQ.search(s) and any(ch.isdigit() for ch in s))):
        return RouteDecision("tool", "run_py_multihop", "agent", "code_execution")
    # 3b) BBH logical deduction -> tool agent (math word problems stay on core:
    # routing them to the 144M tool model measured worse, 4/40 -> 1/40)
    if _RE_LOGICAL_DED.search(s):
        return RouteDecision("tool", "run_py_multihop", "agent", "logical_deduction")
    # 3) CALC-routed logic categories
    if _RE_LOGIC_MOD.search(s) or _RE_LOGIC_BOOL.search(s) or _RE_LOGIC_TRUTH.search(s):
        return RouteDecision("tool", "calc_logic", "agent", "logic_calc")
    # 4) knowledge / search / deterministic tools
    if _RE_SEARCH_EXPLICIT.search(s):
        return RouteDecision("tool", None, "agent", "search_explicit")
    if _RE_UNIT.search(s) or _RE_LOOKUP.search(s):
        return RouteDecision("tool", None, "agent", "helper_tool")
    if _RE_DATE.search(s) and re.search(r"\b(weekday|day of the week|which day|what day|days? between)\b", low):
        return RouteDecision("tool", None, "agent", "date_tool")
    if _KNOWLEDGE_KW.search(s):
        return RouteDecision("tool", None, "agent", "knowledge_search")
    # 5) pure reasoning
    return RouteDecision("core", None, "direct", "pure_reasoning")


class Dispatcher:
    """Owns both checkpoints and serves requests through the routing rules."""

    def __init__(self, core_ckpt: str | Path = DEFAULT_CORE, tool_ckpt: str | Path = DEFAULT_TOOL,
                 device: str = "cuda", tokenizer=None, tot_samples: int = 0):
        self.core_ckpt = str(core_ckpt)
        self.tool_ckpt = str(tool_ckpt)
        self.device = device
        self.tokenizer = tokenizer
        self.tot_samples = int(tot_samples)
        self._models = {}

    def _get(self, key: str):
        if key not in self._models:
            from .checkpoint import load_model
            path = self.core_ckpt if key == "core" else self.tool_ckpt
            model, _state = load_model(path, device=self.device, use_ema=True)
            model.eval()
            self._models[key] = model
        return self._models[key]

    def available_loras(self, model) -> tuple:
        return tuple(getattr(model.cfg, "lora_names", ()) or ())

    def answer(self, instruction: str, max_new_tokens: int = 256, decision: Optional[RouteDecision] = None) -> dict:
        from .agent import Agent, AgentConfig
        from .sft import prompt_text
        dec = decision or route_instruction(instruction, self.tokenizer)
        if dec.mode == "solver":
            from .tools.solvers import solve_symbolic
            solved = solve_symbolic(instruction)
            if solved is not None:
                ans = solved[1]
                return {"answer": ans, "text": f"Answer: {ans}", "trace": {"solver": dec.reason, "answer": ans},
                        "route": dec, "lora_used": None}
        model = self._get(dec.model_key)
        lora = dec.lora
        if lora and lora not in self.available_loras(model):
            lora = None  # adapter not present in this checkpoint
        if hasattr(model, "set_lora"):
            model.set_lora(lora)
        tok = self.tokenizer
        if dec.mode == "agent":
            tot = self.tot_samples if (dec.reason == "logic_calc" and self.tot_samples > 1) else 0
            cfg = AgentConfig(max_new_tokens=max_new_tokens, use_tools=True, guided=True, temperature=0.0,
                              tot_samples=tot, tot_temperature=0.7)
            tr = Agent(model, tok, cfg).run(instruction)
            out = {"answer": tr.get("answer", ""), "text": tr.get("final_text", ""), "trace": tr,
                   "route": dec, "lora_used": lora}
            return out
        # direct greedy generation (plain instruction template)
        prompt = prompt_text(instruction, "plain")
        ids = tok.encode(prompt)
        max_seq = int(model.cfg.max_seq_len)
        if len(ids) >= max_seq:
            ids = ids[-(max_seq - 1):]
        import torch
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device); gen.manual_seed(0)
        with torch.no_grad():
            out_ids, out_mask = model.generate_batch(
                x, attention_mask=torch.ones_like(x, dtype=torch.bool), max_new_tokens=max_new_tokens,
                eos_id=tok.eos_id, pad_id=tok.pad_id, temperature=0.0, generator=gen,
            )
        row, m = out_ids[0].tolist(), out_mask[0].tolist()
        toks = []
        for tid, ok in zip(row, m):
            if not ok:
                break
            if tid == tok.eos_id:
                break
            toks.append(tid)
        text = tok.decode(toks)
        from .adaptive import extract_answer
        return {"answer": extract_answer(text), "text": text, "trace": None, "route": dec, "lora_used": lora}
