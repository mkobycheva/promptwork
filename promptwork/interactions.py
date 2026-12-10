"""Shared interaction record and fixed history-window selection for both axes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Interaction:
    id: str
    source: str
    language: str
    msg_index: int
    user_turn_no: int
    history: list[dict]
    response: str
    followup: str


def history_window(messages, k_messages=5):
    """Choose the history once; never shrink it again after adding a follow-up."""
    if k_messages < 1:
        raise ValueError('k_messages must be positive')
    history = [{'role':m['role'],'content':m['content']}
               for m in messages if m['content'].strip()][-k_messages:]
    while history and history[0]['role'] == 'assistant':
        history.pop(0)
    if any(m['role'] != ('user' if i % 2 == 0 else 'assistant')
           for i,m in enumerate(history)):
        return []
    return history
