"""Token-aligned scoring with lazy HF loading and bounded response-only logits."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np
from .interactions import Interaction, null_partners
from .metrics import summarize_advantages

# Kleine Buening et al., arXiv:2603.12273; public reference repository:
# https://github.com/lasgroup/user_interactions (Apache-2.0). Independent measurement implementation.
HINDSIGHT_TEMPLATE = (
    '=== HINDSIGHT CONTEXT ===\n'
    '[The following is a future user message. Use this to guide your answer to the user prompt.]\n'
    '{followup}'
)


class Backend(Protocol):
    tokenizer: object

    def token_logprobs(self, prompt_ids: list[int], response_ids: list[int]) -> np.ndarray:
        """One log probability per response token, in original response order."""
        ...


class FakeTokenizer:
    """Deterministic character IDs and a reserved EOS, for synthetic tests only."""
    eos_token = '</s>'
    eos_token_id = 1
    pad_token_id = 0
    chat_template = 'synthetic-test-template'

    def __call__(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError('Synthetic tokenizer expects explicit special tokens')
        ids = []
        while text:
            if text.startswith(self.eos_token):
                ids.append(self.eos_token_id)
                text = text[len(self.eos_token):]
            else:
                ids.append(ord(text[0]) + 2)
                text = text[1:]
        return {'input_ids': ids}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        if tokenize:
            raise ValueError('Render before tokenizing')
        return ''.join(m['role'] + ':' + m['content'] + '\n' for m in messages) + (
            'assistant:' if add_generation_prompt else '')


class FakeBackend:
    """A fixed log-prob increase on one response ID when a prompt keyword occurs."""
    def __init__(self, keyword='signal', response_id=None):
        self.tokenizer = FakeTokenizer()
        self.keyword_ids = self.tokenizer(keyword)['input_ids']
        self.response_id = ord('Z') + 2 if response_id is None else response_id

    def token_logprobs(self, prompt_ids, response_ids):
        pattern = self.keyword_ids
        present = any(prompt_ids[i:i + len(pattern)] == pattern
                      for i in range(len(prompt_ids) - len(pattern) + 1))
        return np.array([-2. + float(present and token == self.response_id)
                         for token in response_ids], dtype=np.float64)

    def batch_token_logprobs(self, prompts, responses):
        return [self.token_logprobs(p, r) for p, r in zip(prompts, responses)]


class HFBackend:
    """Offline local snapshot; no embedding model, generation, cache or training.

    Local-loading conventions intentionally duplicate the existing observer setup.
    Consolidating loaders is a follow-up; this package does not import observers.
    """
    def __init__(self, model_path, device=None, seed=42):
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError('model must be an existing local snapshot directory')
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.manual_seed(seed)
        self.device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        if self.device not in ('mps', 'cpu'):
            raise ValueError('Only mps and cpu are supported')
        if self.device == 'mps' and not torch.backends.mps.is_available():
            raise ValueError('MPS unavailable; select cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if not self.tokenizer.chat_template:
            raise ValueError('The measuring model must have a chat template')
        self.model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True)
        self.model.to(device=self.device, dtype=torch.float32).eval()
        self.path = str(path)

    @classmethod
    def from_loaded_model(cls, model, tokenizer):
        """Reuse an observer as-is: no load, cast, device move or extra model copy."""
        import torch
        backend = cls.__new__(cls)
        backend.torch, backend.model, backend.tokenizer = torch, model, tokenizer
        backend.device = str(next(model.parameters()).device)
        return backend

    def token_logprobs(self, prompt_ids, response_ids):
        return self.batch_token_logprobs([prompt_ids], [response_ids])[0]

    def batch_token_logprobs(self, prompts, responses):
        """Left-pad contexts, right-pad responses, and use mask-derived positions.

        Only response prediction hidden states reach lm_head, in chunks of 32
        actual response tokens. No [batch,full_sequence,vocabulary] tensor exists.
        """
        if len(prompts) != len(responses) or any(not p or not r for p, r in zip(prompts, responses)):
            raise ValueError('Expected matching nonempty prompts/responses')
        if not prompts:
            return []
        torch = self.torch
        c, r = max(map(len, prompts)), max(map(len, responses))
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        if pad is None:
            raise ValueError('Tokenizer requires a pad or EOS token ID')
        ids, masks = [], []
        for prompt, response in zip(prompts, responses):
            left, right = c - len(prompt), r - len(response)
            ids.append([pad] * left + prompt + response + [pad] * right)
            masks.append([0] * left + [1] * (len(prompt) + len(response)) + [0] * right)
        ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        mask = torch.tensor(masks, dtype=torch.long, device=self.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        base = getattr(self.model, self.model.base_model_prefix)
        head = self.model.get_output_embeddings()
        result = [np.empty(len(response), dtype=np.float64) for response in responses]
        locations = [(b, j) for b, response in enumerate(responses) for j in range(len(response))]
        with torch.no_grad():
            hidden = base(input_ids=ids, attention_mask=mask, position_ids=positions,
                          use_cache=False, return_dict=True).last_hidden_state
            for start in range(0, len(locations), 32):
                chunk = locations[start:start + 32]
                batch = torch.tensor([b for b, j in chunk], device=self.device)
                at = torch.tensor([c - 1 + j for b, j in chunk], device=self.device)
                targets = torch.tensor([responses[b][j] for b, j in chunk], device=self.device)
                logits = head(hidden[batch, at]).float()
                logp = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]
                values = logp.cpu().numpy()
                for (b, j), value in zip(chunk, values):
                    result[b][j] = float(value)
        return result


def _render(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_ids(tokenizer, history, followup=None, max_prompt_tokens=2048):
    """None means the base prompt; an empty followup still creates the fixed block."""
    if max_prompt_tokens < 1:
        raise ValueError('max_prompt_tokens must be positive')
    messages = [dict(m) for m in history]
    if followup is not None:
        messages.append({'role': 'assistant',
                         'content': HINDSIGHT_TEMPLATE.format(followup=followup.strip())})
    ids = tokenizer(_render(tokenizer, messages), add_special_tokens=False)['input_ids']
    if not ids:
        raise ValueError('Prompt has no tokens')
    return ids[-max_prompt_tokens:], max(0, len(ids) - max_prompt_tokens)


def response_ids(tokenizer, response, append_eos=True, max_response_tokens=512):
    if max_response_tokens < 1:
        raise ValueError('max_response_tokens must be positive')
    text = response.rstrip()
    if append_eos:
        if not tokenizer.eos_token:
            raise ValueError('append_eos requires a tokenizer EOS token')
        text += tokenizer.eos_token
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    if not ids:
        raise ValueError('Response has no tokens')
    return ids[:max_response_tokens], max(0, len(ids) - max_response_tokens)


@dataclass
class Prepared:
    base_prompt: list[int]
    hindsight_prompt: list[int]
    response: list[int]
    base_removed: int
    hindsight_removed: int
    response_removed: int


def prepare(interaction, tokenizer, max_prompt_tokens=2048, max_response_tokens=512, append_eos=True):
    base, b = prompt_ids(tokenizer, interaction.history, None, max_prompt_tokens)
    hindsight, h = prompt_ids(tokenizer, interaction.history, interaction.followup, max_prompt_tokens)
    first, r = response_ids(tokenizer, interaction.response, append_eos, max_response_tokens)
    second, _ = response_ids(tokenizer, interaction.response, append_eos, max_response_tokens)
    if first != second:
        raise AssertionError('Base and hindsight response IDs must be identical')
    return Prepared(base, hindsight, first, b, h, r)


def batched_logprobs(backend, prompts, responses, batch_size=4, *, conversation_ids=None):
    """Sort requests by length and restore caller order; generic backends may loop."""
    if batch_size < 1 or len(prompts) != len(responses):
        raise ValueError('Invalid batch size or request lengths')
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]) + len(responses[i]), i))
    result = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        p, r = [prompts[i] for i in indices], [responses[i] for i in indices]
        method = getattr(backend, 'batch_token_logprobs', None)
        values = method(p, r) if method else [backend.token_logprobs(a, b) for a, b in zip(p, r)]
        if len(values) != len(indices):
            raise ValueError('Backend returned wrong batch length')
        for i, value in zip(indices, values):
            value = np.asarray(value, dtype=np.float64)
            if value.shape != (len(responses[i]),) or not np.isfinite(value).all():
                error = ValueError('Backend returned invalid log probabilities' +
                    (f' for conversation {conversation_ids[i]}' if conversation_ids is not None else ''))
                if conversation_ids is not None:
                    error.conversation_id = conversation_ids[i]
                raise error
            result[i] = value
    return result


def preflight(backend, batch_size=4):
    """Return a serializable outcome, including failed or uncomputable comparisons."""
    result = {'passed': False, 'rtol': 1e-4, 'atol': 1e-4, 'max_abs_difference': None}
    try:
        tok = backend.tokenizer
        requests = [([{'role': 'user', 'content': 'Synthetic ' + 'x' * i}], 'Z' * (i + 1))
                    for i in (1, 3, 7)]
        prompts = [prompt_ids(tok, h, None, 256)[0] for h, y in requests]
        responses = [response_ids(tok, y, True, 64)[0] for h, y in requests]
        batch = batched_logprobs(backend, prompts, responses, max(2, batch_size))
        single = batched_logprobs(backend, prompts, responses, 1)
        result['max_abs_difference'] = max(float(np.max(np.abs(a - b))) for a,b in zip(batch,single))
        result['passed'] = all(np.allclose(a,b,rtol=1e-4,atol=1e-4) for a,b in zip(batch,single))
    except Exception as error:
        result['error_type'] = type(error).__name__  # Never echo inputs/token strings.
    return result


def score_interactions(interactions: list[Interaction], backend: Backend, *, tau=.1,
                       max_prompt_tokens=2048, max_response_tokens=512, append_eos=True,
                       batch_size=4, null_control=False, seed=42):
    """Return rows, numeric advantage arrays, and aggregate truncation/null metadata."""
    prepared = [prepare(i, backend.tokenizer, max_prompt_tokens, max_response_tokens, append_eos)
                for i in interactions]
    responses = [p.response for p in prepared]
    ids = [item.id for item in interactions]
    base = batched_logprobs(backend, [p.base_prompt for p in prepared], responses, batch_size, conversation_ids=ids)
    hindsight = batched_logprobs(backend, [p.hindsight_prompt for p in prepared], responses, batch_size, conversation_ids=ids)
    partners = null_partners(interactions, seed) if null_control else [None] * len(interactions)
    null, null_removed = {}, 0
    indices = [i for i, j in enumerate(partners) if j is not None]
    if indices:
        prompts = []
        for i in indices:
            p, removed = prompt_ids(backend.tokenizer, interactions[i].history,
                                   interactions[partners[i]].followup, max_prompt_tokens)
            prompts.append(p)
            null_removed += bool(removed)
        values = batched_logprobs(backend, prompts, [responses[i] for i in indices], batch_size,
                                  conversation_ids=[ids[i] for i in indices])
        null = dict(zip(indices, values))
    rows, advantages = [], []
    for i, (item, p) in enumerate(zip(interactions, prepared)):
        metrics = summarize_advantages(base[i], hindsight[i], tau, null.get(i))
        if null_control and i not in null:
            metrics.update(mean_A_null=None, mean_abs_A_null=None,
                           frac_abs_gt_tau_null=None, specificity=None)
        rows.append({'id': item.id, 'source': item.source, 'language': item.language,
                     'msg_index': item.msg_index, 'user_turn_no': item.user_turn_no, **metrics,
                     'n_truncated': p.base_removed + p.hindsight_removed + p.response_removed,
                     'prompt_truncated': bool(p.base_removed or p.hindsight_removed),
                     'response_truncated': bool(p.response_removed)})
        advantages.append(hindsight[i] - base[i])
    return rows, advantages, {'null_unavailable': len(interactions) - len(indices) if null_control else 0,
                              'null_prompt_truncated_interactions': null_removed}
