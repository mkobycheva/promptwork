"""Forward influence on an explicitly supplied dialogue reference answer."""
from .interactions import Interaction, history_window
from .token_scoring import prepare_pair, score_changes

FORWARD_PROBE = "Based only on the conversation above, what is the correct final answer? Reply with the answer only."


def reference_answer(conversation):
    answer = conversation.get('reference_answer')
    return answer if isinstance(answer, str) and answer.strip() else None


def extract_interactions(conversations, k_messages=5):
    result = []
    for conversation in conversations:
        messages = conversation['turns']
        reference = reference_answer(conversation)
        if reference is None:
            continue
        user_no = 0
        for index, message in enumerate(messages):
            if message['role'] != 'user':
                continue
            user_no += 1
            if user_no == 1:
                continue
            history = history_window(messages[:index], k_messages)
            if not history or history[-1]['role'] != 'assistant':
                continue
            result.append(Interaction(conversation['id'], conversation['source'],
                conversation['language'], index, user_no, history, reference, message['content']))
    return result


def prepare(interaction, tokenizer, **limits):
    probe = {'role':'user','content':FORWARD_PROBE}
    before = [*interaction.history, probe]
    after = [*interaction.history, {'role':'user','content':interaction.followup.strip()}, probe]
    return prepare_pair(tokenizer, before, after, interaction.response, **limits)


def score_interactions(interactions, backend, **limits):
    return score_changes(interactions, backend, prepare, **limits)
