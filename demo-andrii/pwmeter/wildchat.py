"""WildChat loader; candidates = assistant replies, z* = the last reply."""
from __future__ import annotations

from .observers import Candidate


def candidates_from_conversation(messages: list[dict], max_chars: int = 300):
    """Distinct assistant replies as candidates; z* = the last one."""
    seen, cands = set(), []
    for m in messages:
        if m["role"] == "assistant":
            t = m["content"].strip()[:max_chars]
            if t and t not in seen:
                seen.add(t)
                cands.append(Candidate(text=t))
    return cands, len(cands) - 1
