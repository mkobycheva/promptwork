"""Hindsight prompt construction; token scoring is shared with Forward."""
from ..token_scoring import prepare_pair, score_changes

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
