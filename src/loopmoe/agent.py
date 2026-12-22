"""External agent loop around LoopMoE: tools, guided decoding, verification.

The trained model writes responses in a simple line-oriented protocol::

    ### Instruction:
    <instruction>
    Tools: CALC(expression), word_count(text), ...
    ### Response:
    TOOL: CALC(12 + 7 * 3)                 <- tool call (turn ends)
    ...then the agent appends the result and asks again...
    ...TOOL: CALC(12 + 7 * 3)
    OBSERVATION: 33
    <the model now writes its final answer, ending in #### 33 or Answer: ...>

Components
----------
* ``ToolCallGrammar`` / ``AnswerGrammar``: deterministic finite-state grammars over
  UTF-8 token pieces, applied as logits processors during cached decoding
  (FSM / grammar-guided decoding: tool lines must be syntactically valid,
  numeric ``####`` answers may contain only number characters).
* ``detect_tool_intent``: a small rule-based planner deciding when a tool call is
  obviously useful (arithmetic expressions, word counts, unit conversions,
  date questions, local lookup-table facts).
* Best-of-N verifier and self-consistency majority voting over sampled answers.
* Trace logging (every step stored in the returned trace dict, JSON-safe) for
  the dashboard (tool use, loop counts, candidate verification).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .adaptive import extract_answer, normalize_answer
from .sft import PLAIN_TEMPLATE, TOOL_TEMPLATE, TOOLS_BLOCK, prompt_text
from .tools import TOOL_NAMES, call_tool
from .tools import notes as note_store

_ROOT = Path(__file__).resolve().parents[2]
_LOOKUP_KEYS: Optional[List[str]] = None

# ------------------------------------------------------------------ config


@dataclass
class AgentConfig:
    max_tool_steps: int = 3
    max_new_tokens: int = 200
    tool_max_new_tokens: int = 48
    use_tools: bool = True
    guided: bool = True
    temperature: float = 0.0
    top_k: Optional[int] = 50
    top_p: float = 0.95
    self_consistency: int = 0          # >1: sample K answers and majority vote
    consistency_temperature: float = 0.7
    best_of_n: int = 1                 # >1: sample N candidates, pick by verifier
    best_of_temperature: float = 0.7
    tot_samples: int = 0               # >1: Tree-of-Thoughts tool search with execution verifier
    tot_temperature: float = 0.7
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------- FSM grammars
_NUM_CHARS = set("0123456789+-.,/ ()")
_TEXT_FORBIDDEN = {"\n", "\r"}
_MARKER_NUM_RE = re.compile(r"^\s*####\s?")
_MARKER_NUM_ANY_RE = re.compile(r"^\s*####\s*(.*)$")
_MARKER_TEXT_RE = re.compile(r"^\s*Answer:\s*(.*)$", re.IGNORECASE)
_NUMERAL_DONE_RE = re.compile(r"\d")
_FULL_TOOL_RE = re.compile(r"^TOOL: ([A-Za-z_]+)\(([^\n]*)\)$")
_FULL_TOOL_NL_RE = re.compile(r"^TOOL: ([A-Za-z_]+)\(([^\n]*)\)\n$")
TOOL_PREFIX = "TOOL: "


class AnswerGrammar:
    """Constrain the value after ``####`` (numeric) or ``Answer:`` (text).

    While the response is free text every token is allowed.  As soon as the
    current line is a ``####`` marker the next characters are restricted to
    numeric characters plus a terminating newline / EOS; after ``Answer:``
    only a single line of text is allowed (ended by newline or EOS).
    """

    name = "answer"

    def allowed_ids(self, text: str, pieces: Sequence[str], eos_id: Optional[int]) -> Optional[List[int]]:
        line = text.rsplit("\n", 1)[-1]
        m_num = _MARKER_NUM_ANY_RE.match(line)
        if m_num is not None:
            val = m_num.group(1)
            # Accept the marker itself plus numeric chars only.
            if any(ch not in _NUM_CHARS for ch in val):
                return None  # malformed value: stop constraining
            if len(val) >= 28:
                allowed = ["\n"]
                ids = [i for i, p in enumerate(pieces) if p == "\n"]
                if eos_id is not None:
                    ids.append(eos_id)
                return ids
            has_digit = bool(_NUMERAL_DONE_RE.search(val))
            ids: List[int] = []
            for i, p in enumerate(pieces):
                if p == "":
                    continue
                if all(ch in _NUM_CHARS for ch in p):
                    ids.append(i)
                elif p.strip("\r") == "\n" or (p.endswith("\n") and all(ch in _NUM_CHARS for ch in p[:-1])):
                    if has_digit:
                        ids.append(i)
            if has_digit and eos_id is not None:
                ids.append(eos_id)
            return ids
        m_txt = _MARKER_TEXT_RE.match(line)
        if m_txt is not None:
            val = m_txt.group(1)
            if len(val) >= 900:
                ids = [i for i, p in enumerate(pieces) if p == "\n"]
                if eos_id is not None:
                    ids.append(eos_id)
                return ids
            ids = []
            for i, p in enumerate(pieces):
                if p == "":
                    continue
                if p == "\n" or p == "\r\n":
                    if val:
                        ids.append(i)
                    continue
                if any(ch in _TEXT_FORBIDDEN for ch in p):
                    continue
                ids.append(i)
            if eos_id is not None:
                ids.append(eos_id)
            return ids
        return None


class ToolCallGrammar:
    """Force the whole response to be one syntactically valid tool call line.

    Language: ``TOOL: <name>(<arg>)`` with ``<name>`` from ``tool_names`` and
    ``<arg>`` any single-line text; optionally followed by a newline and EOS.
    """

    name = "tool_call"

    def __init__(self, tool_names: Sequence[str] = TOOL_NAMES, max_len: int = 160):
        self.tool_names = list(tool_names)
        self.max_len = int(max_len)

    def _valid_prefix(self, s: str) -> bool:
        if s == "":
            return True
        if len(s) > self.max_len:
            return False
        if "\n" in s:
            head, rest = s.split("\n", 1)
            return bool(_FULL_TOOL_RE.match(head)) and rest == ""
        if len(s) <= len(TOOL_PREFIX):
            return TOOL_PREFIX.startswith(s)
        if not s.startswith(TOOL_PREFIX):
            return False
        rest = s[len(TOOL_PREFIX):]
        if "(" not in rest:
            return any(name.startswith(rest) for name in self.tool_names) and ")" not in rest
        name, arg = rest.split("(", 1)
        if name not in self.tool_names:
            return False
        return True  # single-line argument (may itself contain parentheses)

    def _complete(self, s: str) -> bool:
        s2 = s[:-1] if s.endswith("\n") else s
        m = _FULL_TOOL_RE.match(s2)
        if not m:
            return False
        return m.group(1) in self.tool_names

    def allowed_ids(self, text: str, pieces: Sequence[str], eos_id: Optional[int]) -> Optional[List[int]]:
        ids: List[int] = []
        for i, p in enumerate(pieces):
            if p == "":
                continue
            if self._valid_prefix(text + p):
                ids.append(i)
        if eos_id is not None and self._complete(text):
            ids.append(eos_id)
        return ids


class FSMProcessor:
    """Adapter turning an FSM grammar into a ``generate_batch`` logits processor."""

    def __init__(self, tokenizer, grammar, max_cache: int = 1024):
        self.tok = tokenizer
        self.grammar = grammar
        self.eos_id = getattr(tokenizer, "eos_id", None)
        pieces = getattr(tokenizer, "_fsm_pieces", None)
        if pieces is None:
            tb = tokenizer.token_bytes
            pieces = [b.decode("utf-8", errors="replace") for b in tb]
            tokenizer._fsm_pieces = pieces
        self.pieces = pieces
        self._cache: Dict[str, Optional[List[int]]] = {}
        self._max_cache = max_cache

    def __call__(self, logits: torch.Tensor, gen_lists: List[List[int]]) -> torch.Tensor:
        out = logits.clone()
        for b in range(logits.shape[0]):
            text = self.tok.decode(gen_lists[b])
            if text in self._cache:
                allowed = self._cache[text]
            else:
                allowed = self.grammar.allowed_ids(text, self.pieces, self.eos_id)
                if len(self._cache) < self._max_cache:
                    self._cache[text] = allowed
            if allowed is not None and len(allowed) > 0:
                idx = torch.tensor(allowed, dtype=torch.long, device=out.device)
                row = torch.full_like(out[b], float("-inf"))
                row[idx] = out[b, idx]
                out[b] = row
        return out


# ---------------------------------------------------------- tool intent rules
def _lookup_keys() -> List[str]:
    global _LOOKUP_KEYS
    if _LOOKUP_KEYS is None:
        try:
            data = json.loads((_ROOT / "data" / "lookup.json").read_text(encoding="utf-8"))
            _LOOKUP_KEYS = sorted((str(k).lower() for k in data.keys()), key=len, reverse=True)
        except Exception:
            _LOOKUP_KEYS = []
    return _LOOKUP_KEYS


_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
# Typographic operators used by the synthetic math prompts (and by humans):
# normalise them to the ASCII operators the CALC evaluator understands.
_ARITH_OPS = str.maketrans({
    "×": "*", "✕": "*", "·": "*", "∙": "*", "⋅": "*",
    "÷": "/", "∕": "/", "−": "-", "–": "-", "—": "-",
})


def _extract_arith(instruction: str) -> Optional[str]:
    s = instruction.strip()
    if _ISO_DATE_RE.search(s):
        return None
    patterns = [
        r"compute\s+(.+?)(?:\.\s|\.$|$)",
        r"calculate\s+(?:the\s+value\s+of\s+)?(.+?)(?:\.\s|\.$|$)",
        r"evaluate\s+(.+?)(?:\.\s|\.$|$)",
        r"what\s+is\s+(.+?)(?:\?|\.\s|\.$|$)",
        r"what's\s+(.+?)(?:\?|\.\s|\.$|$)",
        r"how\s+much\s+is\s+(.+?)(?:\?|\.\s|\.$|$)",
    ]
    cands: List[str] = []
    low = s.lower()
    for pat in patterns:
        m = re.search(pat, low)
        if m:
            cands.append(s[m.start(1):m.end(1)])
    if not cands and re.fullmatch(r"[0-9(+\-*/%.×÷− ]+", s):
        cands.append(s)
    for cand in cands:
        cand = cand.strip().rstrip(".?,;:").translate(_ARITH_OPS)
        if not cand or len(cand) > 120:
            continue
        if not re.fullmatch(r"[0-9+\-*/%(). ]+", cand):
            continue
        if not re.search(r"\d", cand) or not re.search(r"[+\-*/%]", cand):
            continue
        if not re.search(r"\d\s*[+\-*/%]\s*[(\d]", cand) and not re.search(r"[)]\s*[+\-*/%]\s*\d", cand):
            continue
        res = call_tool("CALC", cand)
        if not res.startswith("ERROR"):
            return cand
    return None


def detect_tool_intent(instruction: str) -> Optional[Tuple[str, str]]:
    """Rule-based planner: return ``(tool, arg)`` when a tool is clearly indicated."""
    s = " ".join(str(instruction).strip().split())
    low = s.lower()
    if not s:
        return None

    # Explicit search_<group>(query) call in the instruction
    m = re.fullmatch(r"(search_(?:wiki|code|science|books|general_qa))\((.+)\)", s, re.IGNORECASE)
    if m:
        return (m.group(1).lower(), m.group(2).strip())
    # Natural-language offline search requests ("search Wikipedia for X", "look up X in books")
    _DOMAINS = (
        r"wikipedia|wiki|wikihow|wikivoyage|code|stackoverflow|stack\s*overflow|science|papers?|"
        r"books?|gutenberg|general\s*qa"
    )
    _DOMAIN_MAP = {
        "wikipedia": "wiki", "wiki": "wiki", "wikihow": "wiki", "wikivoyage": "wiki",
        "code": "code", "stackoverflow": "code", "stack_overflow": "code",
        "science": "science", "paper": "science", "papers": "science",
        "book": "books", "books": "books", "gutenberg": "books",
        "general_qa": "general_qa",
    }
    m = re.match(
        r"(?:search|look\s+up|lookup|find)\s+(?:in\s+)?(?:the\s+)?(" + _DOMAINS + r")\b"
        r"(?:\s+(?:for|about|on|of))?\s*[:\-]?\s*(.+)$",
        low,
    )
    if m:
        grp = _DOMAIN_MAP.get(m.group(1).replace(" ", "_"))
        q = s[m.start(2):m.end(2)].strip(" ?.!,:;\"'")
        if grp and q:
            return (f"search_{grp}", q)
    m = re.match(
        r"(?:search|look\s+up|lookup|find)\s+(?:for\s+)?(.+?)\s+(?:in|from|on)\s+(?:the\s+)?(" + _DOMAINS + r")\s*$",
        low,
    )
    if m:
        grp = _DOMAIN_MAP.get(m.group(2).replace(" ", "_"))
        q = s[m.start(1):m.end(1)].strip(" ?.!,:;\"'")
        if grp and q:
            return (f"search_{grp}", q)

    # Explicit lookup(...) call in the instruction
    m = re.fullmatch(r"lookup\((.+)\)", s, re.IGNORECASE)
    if m:
        return ("lookup", m.group(1).strip())
    if "look up" in low:
        topic = re.sub(r"^.*?look up\s+", "", s, flags=re.IGNORECASE).strip(" ?.!,:;\"'")
        if topic:
            return ("lookup", topic)

    # Word count with a quoted text
    if re.search(r"\b(count the words?|how many words|word count)\b", low):
        m = re.search(r"[\"“'‘](.+?)[\"”'’]", s)
        if m:
            return ("word_count", m.group(1))

    # Unit conversion
    m = re.search(
        r"\bconvert\s+(-?\d+(?:\.\d+)?)\s*([A-Za-z°]+)\s+(?:to|into)\s+([A-Za-z°]+)\b",
        s, re.IGNORECASE,
    )
    if m:
        return ("unit_convert", f"{m.group(1)} {m.group(2)} {m.group(3)}")

    # Dates
    dates = _ISO_DATE_RE.findall(s)
    if len(dates) >= 2 and re.search(r"\b(between|days?)\b", low):
        return ("date", f"{dates[0]}, {dates[1]}")
    if len(dates) == 1 and re.search(r"\b(weekday|day of the week|which day|what day)\b", low):
        return ("date", dates[0])

    # Local lookup table facts
    for key in _lookup_keys():
        if len(key) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", low):
            if not _extract_arith(s):
                return ("lookup", key)

    # Arithmetic expression
    expr = _extract_arith(s)
    if expr is not None:
        return ("CALC", expr)
    return None


# ------------------------------------------------------------------- parsing
def parse_tool_call_text(text: str) -> Optional[Tuple[str, str, str]]:
    """Parse a response that is a single ``TOOL: name(arg)`` line."""
    if not text or "####" in text or re.search(r"^\s*Answer:", text, re.MULTILINE | re.IGNORECASE):
        return None
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^TOOL:\s*([A-Za-z_]+)\((.*)\)\s*$", line)
        if m and m.group(1) in TOOL_NAMES:
            return (m.group(1), m.group(2).strip(), line)
        return None
    return None


def _answer_span(text: str) -> str:
    """Raw final answer text (after the last marker) for display."""
    matches = list(re.finditer(r"(?:####|Answer:)[ \t]*([^\n]+)", text or ""))
    if matches:
        return matches[-1].group(1).strip()
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _numeric_clean(s: str) -> str:
    s = normalize_answer(s).replace(",", "").replace("$", "")
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return repr(f)
    except ValueError:
        return s


def score_candidate(text: str, observation: Optional[str] = None) -> float:
    """Heuristic verifier used for best-of-N selection (higher is better)."""
    if not text or not text.strip():
        return -10.0
    score = 0.0
    span = _answer_span(text)
    pred = extract_answer(text)
    has_marker = ("####" in text) or bool(re.search(r"^\s*Answer:", text, re.MULTILINE | re.IGNORECASE))
    if "####" in text:
        score += 2.0
    elif re.search(r"^\s*Answer:", text, re.MULTILINE | re.IGNORECASE):
        score += 1.5
    else:
        score -= 2.0
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if lines and re.search(r"(?:####|Answer:)", lines[-1]):
        score += 1.0
    if re.search(r"TOOL:\s*[A-Za-z_]+\(", text) and not has_marker:
        score -= 2.0
    try:
        float(pred.replace(",", ""))
        score += 1.0
        if re.search(r"[A-Za-z]{3,}", span):
            score -= 0.5
    except ValueError:
        pass
    if observation:
        obs = str(observation).strip()
        obs_num = None
        try:
            obs_num = float(obs.replace(",", ""))
        except ValueError:
            pass
        if obs_num is not None:
            try:
                if abs(float(pred.replace(",", "")) - obs_num) < 1e-6:
                    score += 3.0
            except ValueError:
                pass
            if obs.lower() in text.lower():
                score += 0.5
        elif obs and normalize_answer(obs) and normalize_answer(obs) in normalize_answer(text):
            score += 2.0
    score -= 0.002 * len(text)
    return score


# -------------------------------------------------------------------- agent
class Agent:
    def __init__(self, model, tokenizer, config: Optional[AgentConfig] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = config or AgentConfig()
        self.stats = {"calls": 0, "tool_calls": 0, "guided_turns": 0, "votes": 0, "verifications": 0}
        self._seed_counter = 0

    # -------------------------------------------------------------- generation
    def _next_seed(self) -> int:
        self._seed_counter += 1
        return int(self.cfg.seed) * 100003 + self._seed_counter

    def _generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
        grammar=None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        tok = self.tokenizer
        pad_id = tok.pad_id if tok.pad_id is not None else 0
        eos_id = tok.eos_id
        prompt_ids = tok.encode(prompt)
        max_seq = int(self.model.cfg.max_seq_len)
        if len(prompt_ids) >= max_seq:
            prompt_ids = prompt_ids[-(max_seq - 1):]
        room = max_seq - len(prompt_ids)
        mnew = max(1, min(int(max_new_tokens), room))
        device = next(self.model.parameters()).device
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        mask = torch.ones((1, len(prompt_ids)), dtype=torch.bool, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed if seed is not None else self._next_seed()))
        processor = FSMProcessor(tok, grammar) if grammar is not None else None
        out_ids, out_mask = self.model.generate_batch(
            ids, attention_mask=mask, max_new_tokens=mnew, eos_id=eos_id, pad_id=pad_id,
            temperature=temperature, top_k=self.cfg.top_k if temperature > 0 else None,
            top_p=self.cfg.top_p if temperature > 0 else 1.0,
            generator=gen, logits_processor=processor,
        )
        row = out_ids[0].tolist()
        mrow = out_mask[0].tolist()
        gen_ids: List[int] = []
        finished = False
        for tid, valid in zip(row, mrow):
            if not valid:
                break
            if eos_id is not None and int(tid) == int(eos_id):
                finished = True
                break
            gen_ids.append(int(tid))
        text = tok.decode(gen_ids)
        if grammar is not None:
            self.stats["guided_turns"] += 1
        return {"text": text, "ids": gen_ids, "finished": finished, "prompt_ids": len(prompt_ids)}

    def _guided_tool_call(self, instruction: str) -> Optional[Dict[str, str]]:
        prompt = prompt_text(instruction, "tools")
        grammar = ToolCallGrammar(TOOL_NAMES)
        g = self._generate(prompt, self.cfg.tool_max_new_tokens, temperature=0.0, grammar=grammar)
        parsed = parse_tool_call_text(g["text"])
        if parsed is None:
            return None
        name, arg, raw = parsed
        return {"tool": name, "arg": arg, "raw": raw, "text": g["text"]}

    def _answer_generate(self, instruction: str, context: str, temperature: float,
                         grammar: bool, seed: Optional[int]) -> Dict[str, Any]:
        ctx = context
        nb = note_store.format_notes()
        if nb:
            ctx = (ctx + "\n" + nb) if ctx else nb
        prompt = prompt_text(instruction, "tools" if self.cfg.use_tools else "plain", ctx)
        gram = AnswerGrammar() if (grammar and self.cfg.guided) else None
        return self._generate(prompt, self.cfg.max_new_tokens, temperature=temperature,
                              grammar=gram, seed=seed)

    # ------------------------------------------------------------------- run
    def run(self, instruction: str) -> Dict[str, Any]:
        cfg = self.cfg
        self.stats["calls"] += 1
        note_store.clear()
        instruction = str(instruction).strip()
        trace: Dict[str, Any] = {
            "instruction": instruction,
            "loops": int(self.model.cfg.n_loops),
            "guided": bool(cfg.guided),
            "steps": [],
            "tool_calls": [],
            "observation": None,
            "answer": "",
            "answer_raw": "",
            "final_text": "",
            "vote": None,
            "candidates": [],
            "observation_override": False,
        }
        planned = detect_tool_intent(instruction) if cfg.use_tools else None
        if planned is not None:
            trace["planned"] = {"tool": planned[0], "arg": planned[1]}
        context = ""
        observation: Optional[str] = None
        final_text = ""

        # ---- Phase 1: planned tool call (model-voiced with guided grammar, router fallback)
        if planned is not None:
            p_tool, p_arg = planned
            source = "router"
            plan_call = {"tool": p_tool, "arg": p_arg, "raw": f"TOOL: {p_tool}({p_arg})"}
            model_call = self._guided_tool_call(instruction) if cfg.guided else None
            chosen = plan_call
            if model_call is not None:
                model_obs = call_tool(model_call["tool"], model_call["arg"])
                plan_obs = call_tool(p_tool, p_arg)
                # The model voices the tool call only when execution agrees with
                # the planner's call; otherwise the planner's exact call is used.
                if (
                    not model_obs.startswith("ERROR")
                    and not plan_obs.startswith("ERROR")
                    and model_obs == plan_obs
                ):
                    chosen, source = model_call, "model"
            obs = call_tool(chosen["tool"], chosen["arg"])
            self.stats["tool_calls"] += 1
            observation = obs
            note_store.auto_note(chosen["tool"], obs)
            context = f"{chosen['raw']}\nOBSERVATION: {obs}"
            trace["tool_calls"].append(
                {"tool": chosen["tool"], "arg": chosen["arg"], "observation": obs, "source": source}
            )
            trace["steps"].append({"kind": "tool_call", "text": chosen["raw"], "source": source,
                                   "observation": obs})
            trace["observation"] = obs

        # ---- Phase 2: final answer (possibly with model-initiated extra tool calls)
        SC = int(cfg.self_consistency)
        BON = int(cfg.best_of_n)
        tool_attempts = 0
        for _attempt in range(max(1, cfg.max_tool_steps) + 1):
            if SC > 1:
                final_text = self._self_consistency(instruction, context, observation, trace)
                break
            if BON > 1:
                final_text = self._best_of_n(instruction, context, observation, trace)
                break
            if cfg.tot_samples > 1 and planned is None and cfg.use_tools and context == "" and tool_attempts == 0:
                tot = self._tot_search(instruction, trace)
                if tot["kind"] == "tool":
                    tool_attempts += 1
                    self.stats["tool_calls"] += 1
                    observation = tot["obs"]
                    context = f"{tot['raw']}\nOBSERVATION: {tot['obs']}"
                    trace["tool_calls"].append(
                        {"tool": tot["tool"], "arg": tot["arg"], "observation": tot["obs"], "source": "tot"}
                    )
                    trace["steps"].append({"kind": "tool_call", "text": tot["raw"], "source": "tot",
                                           "observation": tot["obs"]})
                    trace["observation"] = tot["obs"]
                    note_store.auto_note(tot["tool"], tot["obs"])
                    continue
                if tot["kind"] == "answer":
                    final_text = tot["text"]
                    break
            g = self._answer_generate(instruction, context, temperature=cfg.temperature,
                                      grammar=True, seed=None)
            text = g["text"]
            trace["steps"].append({"kind": "generate", "text": text, "guided": cfg.guided})
            if cfg.use_tools and planned is None and tool_attempts < cfg.max_tool_steps:
                parsed = parse_tool_call_text(text)
                if parsed is not None:
                    tname, targ, raw = parsed
                    obs = call_tool(tname, targ)
                    tool_attempts += 1
                    self.stats["tool_calls"] += 1
                    observation = obs
                    note_store.auto_note(tname, obs)
                    if context:
                        context = context + "\n" + f"{raw}\nOBSERVATION: {obs}"
                    else:
                        context = f"{raw}\nOBSERVATION: {obs}"
                    trace["tool_calls"].append(
                        {"tool": tname, "arg": targ, "observation": obs, "source": "model"}
                    )
                    trace["steps"].append({"kind": "tool_call", "text": raw, "source": "model",
                                           "observation": obs})
                    trace["observation"] = obs
                    continue
            final_text = text
            break

        if not final_text and trace["tool_calls"] and observation:
            # extremely defensive: budget exhausted before any final text
            final_text = f"#### {observation}" if re.fullmatch(r"-?[\d.,]+", observation.strip()) else f"Answer: {observation}"
        trace["final_text"] = final_text
        trace["answer"] = extract_answer(final_text)
        trace["answer_raw"] = _answer_span(final_text)
        if observation is not None and not trace["answer"]:
            trace["answer"] = normalize_answer(observation)
            trace["answer_raw"] = str(observation)
        # A numeric tool observation is authoritative: when the model's final
        # answer contradicts it (or is not a number at all), fall back to it.
        if observation is not None and re.fullmatch(r"-?\d+(?:\.\d+)?", str(observation).strip()):
            obs_txt = str(observation).strip()
            try:
                obs_val = float(obs_txt)
                try:
                    ans_val: Optional[float] = float(_numeric_clean(trace["answer_raw"]))
                except (ValueError, TypeError):
                    ans_val = None
                if ans_val is None or abs(obs_val - ans_val) > 1e-6:
                    trace["observation_override"] = True
                    trace["answer"] = _numeric_clean(obs_txt)
                    trace["answer_raw"] = obs_txt
            except (ValueError, TypeError):
                pass
        return trace

    # ----------------------------------------------------------- test-time compute
    def _tot_search(self, instruction: str, trace: Dict[str, Any]) -> Dict[str, Any]:
        """Tree-of-Thoughts with execution verifier: sample N candidates at
        tot_temperature, execute their tool calls in the sandbox, drop ERROR
        ones and keep the majority-vote valid value (or majority direct answer)."""
        cfg = self.cfg
        n = max(2, int(cfg.tot_samples))
        prompt = prompt_text(instruction, "tools")
        cands: List[Dict[str, Any]] = []
        for _ in range(n):
            g = self._generate(prompt, min(int(cfg.max_new_tokens), 160), temperature=cfg.tot_temperature,
                               seed=self._next_seed())
            text = g["text"]
            cands.append({"text": text, "parsed": parse_tool_call_text(text)})
        tool_cands: List[Dict[str, Any]] = []
        for c in cands:
            if c["parsed"] is None:
                continue
            tname, targ, raw = c["parsed"]
            obs = call_tool(tname, targ)
            if obs.startswith("ERROR"):
                continue
            tool_cands.append({"tool": tname, "arg": targ, "raw": raw, "obs": obs})
        trace["tot"] = {"n": n, "candidates": [c["text"][:160] for c in cands],
                        "valid_tool_calls": len(tool_cands)}
        if tool_cands:
            counts: Dict[str, int] = {}
            first_idx: Dict[str, int] = {}
            for i, tc in enumerate(tool_cands):
                k = normalize_answer(tc["obs"])[:120]
                counts[k] = counts.get(k, 0) + 1
                first_idx.setdefault(k, i)
            best_key = max(counts.items(), key=lambda kv: (kv[1], -first_idx[kv[0]]))[0]
            if counts[best_key] >= 2 and counts[best_key] * 2 > len(tool_cands):
                chosen = tool_cands[first_idx[best_key]]
                trace["tot"]["vote"] = {"value": chosen["obs"][:120], "votes": counts[best_key],
                                        "valid": len(tool_cands)}
                return {"kind": "tool", **chosen}
            # no clear majority among valid tool calls -> fall back to greedy path
            trace["tot"]["vote"] = {"value": None, "votes": counts[best_key], "valid": len(tool_cands)}
            return {"kind": "none"}
        ans_counts: Dict[str, int] = {}
        ans_text: Dict[str, str] = {}
        for c in cands:
            if str(c["text"]).strip().upper().startswith("TOOL:"):
                continue  # malformed tool attempt, not a direct answer
            a = normalize_answer(extract_answer(c["text"]))
            if a:
                ans_counts[a] = ans_counts.get(a, 0) + 1
                ans_text.setdefault(a, c["text"])
        if ans_counts:
            best, cnt = max(ans_counts.items(), key=lambda kv: kv[1])
            if cnt >= 2 and cnt * 2 > len(cands):
                trace["tot"]["vote"] = {"value": best[:120], "votes": cnt}
                return {"kind": "answer", "text": ans_text[best]}
        return {"kind": "none"}

    def _self_consistency(self, instruction: str, context: str, observation: Optional[str],
                          trace: Dict[str, Any]) -> str:
        k = max(2, int(self.cfg.self_consistency))
        samples: List[Dict[str, Any]] = []
        for i in range(k):
            g = self._answer_generate(instruction, context, temperature=self.cfg.consistency_temperature,
                                      grammar=True, seed=self._next_seed())
            samples.append(g)
            trace["steps"].append({"kind": "sample", "index": i, "text": g["text"], "guided": self.cfg.guided})
        answers = [extract_answer(s["text"]) for s in samples]
        counts: Dict[str, int] = {}
        for a in answers:
            counts[a] = counts.get(a, 0) + 1
        self.stats["votes"] += 1
        best_key = None
        best_n = -1
        for a in answers:
            if counts[a] > best_n:
                best_key, best_n = a, counts[a]
        chosen = samples[answers.index(best_key)] if best_key is not None else samples[0]
        trace["vote"] = {
            "k": k, "answers": answers, "winner": best_key, "votes": best_n,
            "temperature": self.cfg.consistency_temperature,
        }
        trace["candidates"] = [{"text": s["text"][:400], "answer": a} for s, a in zip(samples, answers)]
        return chosen["text"]

    def _best_of_n(self, instruction: str, context: str, observation: Optional[str],
                   trace: Dict[str, Any]) -> str:
        n = max(2, int(self.cfg.best_of_n))
        samples: List[Dict[str, Any]] = []
        scored: List[Tuple[float, int, str]] = []
        for i in range(n):
            g = self._answer_generate(instruction, context, temperature=self.cfg.best_of_temperature,
                                      grammar=True, seed=self._next_seed())
            sc = score_candidate(g["text"], observation)
            samples.append({"text": g["text"], "score": round(sc, 3)})
            scored.append((sc, -i, g["text"]))
            self.stats["verifications"] += 1
            trace["steps"].append({"kind": "candidate", "index": i, "score": round(sc, 3),
                                   "text": g["text"], "guided": self.cfg.guided})
        best_text = max(scored)[2]
        trace["candidates"] = samples
        trace["best_of_n"] = {"n": n, "picked_score": round(max(scored)[0], 3)}
        return best_text


def call_agent(model, tokenizer, instruction: str, config: Optional[AgentConfig] = None) -> Dict[str, Any]:
    return Agent(model, tokenizer, config).run(instruction)
