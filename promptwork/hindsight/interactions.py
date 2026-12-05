"""Extract logged assistant-response/user-followup interactions without reindexing."""
from dataclasses import dataclass
from collections.abc import Iterable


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


def extract_interactions(conversations: Iterable[dict], k_messages: int = 5) -> list[Interaction]:
    """Keep valid alternating histories; original empty user turns still count."""
    if k_messages < 1:
        raise ValueError('k_messages must be positive')
    result = []
    for conversation in conversations:
        messages = conversation['turns']
        user_count = 0
        for j, followup in enumerate(messages):
            user_count += followup['role'] == 'user'
            if j == 0 or followup['role'] != 'user' or messages[j - 1]['role'] != 'assistant':
                continue
            response = messages[j - 1]['content']
            if not response.strip():
                continue
            history = history_window(messages[:j - 1], k_messages)
            if not history or history[-1]['role'] != 'user':
                continue
            result.append(Interaction(conversation['id'], conversation['source'],
                conversation['language'], j, user_count, history, response, followup['content']))
    return result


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
