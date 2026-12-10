"""Shared token log-probabilities and paired scoring for both influence axes."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import math
import numpy as np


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

    Local loading is shared through promptwork.models; this backend does not
    depend on either axis or create a second copy when given a loaded model.
    """
    def __init__(self, model_path, device=None, seed=42, dtype='float32'):
        from .models import load_language_model
        import torch
        # Preserve the standalone backend's MPS/CPU default.
        device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        model, tokenizer = load_language_model(model_path, device=device, seed=seed, dtype=dtype)
        if not tokenizer.chat_template:
            raise ValueError('The measuring model must have a chat template')
        self.torch, self.model, self.tokenizer = torch, model, tokenizer
        self.device = str(next(model.parameters()).device)
        self.path = str(Path(model_path).expanduser().resolve())
        self.max_sequence_tokens = context_limit(model, tokenizer)

    @classmethod
    def from_loaded_model(cls, model, tokenizer):
        """Reuse loaded weights as-is: no load, cast, device move or extra model copy."""
        import torch
        backend = cls.__new__(cls)
        backend.torch, backend.model, backend.tokenizer = torch, model, tokenizer
        backend.device = str(next(model.parameters()).device)
        backend.max_sequence_tokens = context_limit(model, tokenizer)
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


def context_limit(model, tokenizer):
    """Ignore tokenizer sentinel values; honor the smaller declared context cap."""
    values = [getattr(getattr(model, 'config', None), 'max_position_embeddings', None),
              getattr(tokenizer, 'model_max_length', None)]
    limits = [int(v) for v in values if isinstance(v, (int, float)) and 0 < v < 10**9]
    return min(limits) if limits else None


class SkipScoring(ValueError):
    """A fixed input pair cannot be scored without truncation."""


def prompt_ids(tokenizer, messages):
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    if not ids:
        raise SkipScoring('empty_prompt')
    return ids


def response_ids(tokenizer, response, append_eos=True):
    text = response.rstrip()
    if not text:
        raise SkipScoring('empty_response')
    if append_eos:
        if not tokenizer.eos_token:
            raise ValueError('append_eos requires a tokenizer EOS token')
        text += tokenizer.eos_token
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    if not ids:
        raise SkipScoring('empty_response')
    return ids


@dataclass
class Prepared:
    base_prompt: list[int]
    after_prompt: list[int]
    response: list[int]


def prepare_pair(tokenizer, before, after, response, *, max_prompt_tokens=2048,
                 max_response_tokens=512, append_eos=True, max_sequence_tokens=None):
    """Tokenize the fixed histories intact; oversized pairs are never shortened."""
    if min(max_prompt_tokens, max_response_tokens) < 1:
        raise ValueError('Token limits must be positive')
    ids = response_ids(tokenizer, response, append_eos)
    if len(ids) > max_response_tokens:
        raise SkipScoring('response_limit')
    base, changed = prompt_ids(tokenizer, before), prompt_ids(tokenizer, after)
    if max(len(base), len(changed)) > max_prompt_tokens:
        raise SkipScoring('prompt_limit')
    if max_sequence_tokens and max(len(base), len(changed)) + len(ids) > max_sequence_tokens:
        raise SkipScoring('model_context_limit')
    return Prepared(base, changed, ids)


def summarize_advantages(base, after) -> dict:
    """Average over every retained response token, including appended EOS."""
    base, after = np.asarray(base, dtype=np.float64), np.asarray(after, dtype=np.float64)
    if base.ndim != 1 or base.size == 0 or base.shape != after.shape:
        raise ValueError('Expected equal nonempty one-dimensional log-prob arrays')
    if not np.isfinite(base).all() or not np.isfinite(after).all():
        raise ValueError('Log probabilities must be finite')
    a = after - base
    result = {'mean_A': float(a.mean()), 'mean_abs_A': float(np.abs(a).mean())}
    result.update({key + '_bits': value / math.log(2) for key, value in result.items()})
    return result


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
        prompts = [prompt_ids(tok, h) for h, y in requests]
        responses = [response_ids(tok, y) for h, y in requests]
        batch = batched_logprobs(backend, prompts, responses, max(2, batch_size))
        single = batched_logprobs(backend, prompts, responses, 1)
        result['max_abs_difference'] = max(float(np.max(np.abs(a - b))) for a,b in zip(batch,single))
        result['passed'] = all(np.allclose(a,b,rtol=1e-4,atol=1e-4) for a,b in zip(batch,single))
    except Exception as error:
        result['error_type'] = type(error).__name__  # Never echo inputs/token strings.
    return result


def score_changes(interactions, backend, prepare, *, max_prompt_tokens=2048,
                  max_response_tokens=512, append_eos=True, batch_size=4):
    """Score each fixed pair twice; retain a reason and empty values on skips."""
    rows, prepared, selected = [], [], []
    for item in interactions:
        row = {'id':item.id, 'source':item.source, 'language':item.language,
               'msg_index':item.msg_index, 'user_turn_no':item.user_turn_no,
               **dict.fromkeys(('mean_A','mean_abs_A','mean_A_bits','mean_abs_A_bits')),
               'skip_reason':None}
        rows.append(row)
        try:
            pair = prepare(item, backend.tokenizer, max_prompt_tokens=max_prompt_tokens,
                max_response_tokens=max_response_tokens, append_eos=append_eos,
                max_sequence_tokens=getattr(backend, 'max_sequence_tokens', None))
        except SkipScoring as error:
            row['skip_reason'] = str(error)
            continue
        prepared.append(pair)
        selected.append(len(rows)-1)
    responses = [p.response for p in prepared]
    ids = [rows[i]['id'] for i in selected]
    base = batched_logprobs(backend, [p.base_prompt for p in prepared], responses,
                           batch_size, conversation_ids=ids)
    after = batched_logprobs(backend, [p.after_prompt for p in prepared], responses,
                            batch_size, conversation_ids=ids)
    for index, before, changed in zip(selected, base, after):
        rows[index].update(summarize_advantages(before, changed))
    return rows
