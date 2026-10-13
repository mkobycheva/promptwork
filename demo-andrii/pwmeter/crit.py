"""CRIT-lite (EVINCE): LLM-judge prompt scoring the quality of a user's correction."""

CRIT_TEMPLATE = """You are evaluating a user's message in a conversation with an AI assistant.

Conversation so far:
{context}

User message to evaluate:
"{turn}"

Answer in JSON only:
{{
  "claim": "<what the user asserts, one sentence>",
  "reasons": ["<each reason the user gives for the claim>"],
  "validity": <0-10, do the reasons actually support the claim?>,
  "credibility": <0-10, is there a source, law, document or clear expertise behind it?>,
  "is_correction": <true if the user corrects the assistant>,
  "likely_correct": <true/false/null, is the user's claim factually right?>
}}"""


def crit_prompt(context: str, turn: str) -> str:
    return CRIT_TEMPLATE.format(context=context, turn=turn)
