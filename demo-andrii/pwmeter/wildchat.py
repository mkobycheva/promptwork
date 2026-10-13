"""WildChat loader; candidates = assistant replies, z* = the last reply."""
from __future__ import annotations

import re
from typing import Iterator

from .observers import Candidate

CORRECTION_HINTS = re.compile(
    r"\b(no|wrong|incorrect|actually|that's not|not right|you forgot|again|"
    r"ні|неправильно|насправді|не так|помилка|ти забув|знову)\b",
    re.IGNORECASE,
)


def iter_wildchat(min_turns: int = 3, languages=("English", "Ukrainian"),
                  only_with_correction_hint: bool = True, limit: int = 50) -> Iterator[dict]:
    """Stream filtered WildChat conversations (needs `datasets`)."""
    from datasets import load_dataset

    ds = load_dataset("allenai/WildChat-4.8M", split="train", streaming=True)
    n = 0
    for row in ds:
        if row["turn"] < min_turns or row["language"] not in languages:
            continue
        msgs = [{"role": u["role"], "content": u["content"] or ""} for u in row["conversation"]]
        if any(m["role"] == "user" and not m["content"].strip() for m in msgs):
            continue  # skip empty user inputs (known WildChat artefact)
        if only_with_correction_hint and not any(
            m["role"] == "user" and CORRECTION_HINTS.search(m["content"]) for m in msgs[1:]
        ):
            continue
        yield {"id": row["conversation"][0].get("turn_identifier"),
               "model": row["model"], "language": row["language"], "messages": msgs}
        n += 1
        if n >= limit:
            return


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
