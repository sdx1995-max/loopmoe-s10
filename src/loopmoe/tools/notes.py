"""Session scratchpad for the agent loop: NOTE(key, value) tool + prompt injection.

``Agent.run`` clears the store at the start of each run; tool observations are
auto-noted, and any explicit ``TOOL: NOTE(key, value)`` call adds to the same
dict.  Before the final answer the agent appends ``[VERIFIED NOTES: ...]`` to
the prompt so intermediate verified values survive long multi-hop sessions.
"""
from __future__ import annotations

import re
from typing import Dict, Optional

_NOTES: Dict[str, str] = {}
MAX_NOTES = 16


def clear() -> None:
    _NOTES.clear()


def all_notes() -> Dict[str, str]:
    return dict(_NOTES)


def note_tool(arg: str) -> str:
    s = str(arg or "").strip()
    if not s:
        return "ERROR: NOTE expects NOTE(key, value)"
    if "," in s:
        key, val = s.split(",", 1)
    elif "=" in s:
        key, val = s.split("=", 1)
    else:
        return "ERROR: NOTE expects NOTE(key, value)"
    key = re.sub(r"\s+", "_", key.strip().strip("\"'"))
    val = val.strip()
    if not key:
        return "ERROR: NOTE needs a key"
    key = key[:60]
    _NOTES[key] = val[:200]
    if len(_NOTES) > MAX_NOTES:
        for k in list(_NOTES.keys())[: len(_NOTES) - MAX_NOTES]:
            _NOTES.pop(k, None)
    return f"Noted {key} = {_NOTES[key]}"


def auto_note(tool: str, observation: str) -> Optional[str]:
    """Auto-store a successful tool observation under a short key."""
    obs = str(observation or "").strip()
    if not obs or obs.startswith("ERROR") or obs.startswith("No results"):
        return None
    base = re.sub(r"[^a-z0-9]+", "_", str(tool).lower()).strip("_") or "obs"
    key = base
    i = 2
    while key in _NOTES:
        key = f"{base}_{i}"
        i += 1
    _NOTES[key[:60]] = obs[:160]
    if len(_NOTES) > MAX_NOTES:
        for k in list(_NOTES.keys())[: len(_NOTES) - MAX_NOTES]:
            _NOTES.pop(k, None)
    return key


def format_notes(notes: Optional[Dict[str, str]] = None) -> str:
    d = _NOTES if notes is None else notes
    if not d:
        return ""
    items = list(d.items())[-MAX_NOTES:]
    return "[VERIFIED NOTES: " + "; ".join(f"{k}={v}" for k, v in items) + "]"
