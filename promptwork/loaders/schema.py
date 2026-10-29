"""Common in-memory schema and backward-compatible JSONL conversion."""
from typing import Literal, TypedDict


class _TurnOptional(TypedDict, total=False):
    labels: dict


class Turn(_TurnOptional):
    role: Literal['user', 'assistant']
    content: str


class _ConversationOptional(TypedDict, total=False):
    meta: dict


class Conversation(_ConversationOptional):
    id: str
    source: Literal['wildchat', 'wildfeedback', 'wildfeedback-curated', 'fixture']
    language: str
    turns: list[Turn]


def from_disk(row: dict) -> Conversation:
    """Validate one record without changing text or annotation values."""
    if not isinstance(row, dict):
        raise ValueError('record must be an object')
    for key in ('conversation_hash', 'language'):
        if not isinstance(row.get(key), str):
            raise ValueError(f'{key} must be a string')
    if not row['conversation_hash']:
        raise ValueError('conversation_hash must not be empty')
    source = row.get('source', 'wildchat')
    if source not in ('wildchat', 'wildfeedback', 'wildfeedback-curated', 'fixture'):
        raise ValueError('invalid source')
    if not isinstance(row.get('turns'), list):
        raise ValueError('turns must be a list')
    for index, turn in enumerate(row['turns']):
        if not isinstance(turn, dict) or turn.get('role') not in ('user', 'assistant'):
            raise ValueError(f'turn {index}: role must be user or assistant')
        if not isinstance(turn.get('content'), str):
            raise ValueError(f'turn {index}: content must be a string')
        if 'labels' in turn and not isinstance(turn['labels'], dict):
            raise ValueError(f'turn {index}: labels must be an object')
    if 'meta' in row and not isinstance(row['meta'], dict):
        raise ValueError('meta must be an object')
    result = {'id': row['conversation_hash'], 'source': source,
              'language': row['language'], 'turns': row['turns']}
    if 'meta' in row:
        result['meta'] = row['meta']
    return result


def to_disk(row: Conversation, *, legacy: bool = False) -> dict:
    """Retain historical key order/bytes when producing legacy WildChat records."""
    result = {'conversation_hash': row['id'], 'language': row['language'], 'turns': row['turns']}
    if not legacy:
        result['source'] = row['source']
    if 'meta' in row:
        result['meta'] = row['meta']
    return result
