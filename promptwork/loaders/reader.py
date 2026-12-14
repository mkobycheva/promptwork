"""Streaming JSONL reader with file/line validation errors."""
import json
from pathlib import Path
from collections.abc import Iterator
from .schema import Conversation, from_disk


def read_jsonl(path, languages=None, min_turns=None, max_turns=None,
               limit=None) -> Iterator[Conversation]:
    """Yield validated records; limit counts emitted conversations, not lines."""
    if limit is not None and limit < 0:
        raise ValueError('limit must be nonnegative')
    if isinstance(languages, str):
        languages = None if languages.casefold() == 'all' else languages.split(',')
    labels = None if languages is None else {s.strip().casefold() for s in languages}
    emitted = 0
    with Path(path).open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            if limit is not None and emitted >= limit:
                return
            if not line.strip():
                continue
            try:
                row = from_disk(json.loads(line))
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{path}:{line_number}: {exc}') from exc
            if labels is not None and row['language'].casefold() not in labels:
                continue
            n = len(row['turns'])
            if min_turns is not None and n < min_turns or max_turns is not None and n > max_turns:
                continue
            emitted += 1
            yield row
