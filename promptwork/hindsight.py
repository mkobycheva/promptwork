"""Hindsight prompt construction; token scoring is shared with Forward."""
from .token_scoring import prepare_pair, score_changes
from .interactions import Interaction, history_window
from collections.abc import Iterable

# Kleine Buening et al., arXiv:2603.12273; public reference repository:
# https://github.com/lasgroup/user_interactions (Apache-2.0). Independent measurement implementation.
HINDSIGHT_TEMPLATE = (
    '=== HINDSIGHT CONTEXT ===\n'
    '[The following is a future user message. Use this to guide your answer to the user prompt.]\n'
    '{followup}'
)


def hindsight_messages(history, followup):
    return [*history, {'role':'assistant',
                      'content':HINDSIGHT_TEMPLATE.format(followup=followup.strip())}]


def prepare(interaction, tokenizer, **limits):
    return prepare_pair(tokenizer, interaction.history,
                        hindsight_messages(interaction.history, interaction.followup),
                        interaction.response, **limits)


def score_interactions(interactions, backend, **limits):
    return score_changes(interactions, backend, prepare, **limits)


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


