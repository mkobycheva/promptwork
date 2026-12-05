"""Forward Influence: candidate-relative scoring pending the token-ratio update.

All probability metrics use bits. Neural and pandas imports are lazy.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import re
import numpy as np



EPS = 1e-12


def _norm(p: Sequence[float]) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, None)
    return p / p.sum()


def uig(p_before: Sequence[float], p_after: Sequence[float], z_idx: int) -> float:
    """User information gain: log2 P_after(z*) - log2 P_before(z*)."""
    a, b = _norm(p_before), _norm(p_after)
    return float(np.log2(b[z_idx]) - np.log2(a[z_idx]))


Message = dict  # {"role": "user" | "assistant", "content": str}


@dataclass
class Candidate:
    text: str                       # what the LLM forward scores
    keywords: Sequence[str] = ()    # only used by KeywordForwardScorer


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(x, float) / max(temperature, 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class ForwardScorer:
    """Base class. Subclasses implement `scores` (unnormalised log-scores)."""

    temperature: float = 1.0  # fixed scoring temperature

    def scores(self, messages: list[Message], candidates: list[Candidate]) -> np.ndarray:
        raise NotImplementedError

    def distribution(self, messages: list[Message], candidates: list[Candidate]) -> np.ndarray:
        return softmax(self.scores(messages, candidates), self.temperature)


# --------------------------------------------------------------------------- toy
class KeywordForwardScorer(ForwardScorer):
    """Toy forward: keyword hits with recency weighting. Smoke tests only."""

    def __init__(self, beta: float = 1.2, recency: float = 0.35):
        self.beta = beta
        self.recency = recency

    def scores(self, messages, candidates):
        out = np.zeros(len(candidates))
        n = len(messages)
        for i, m in enumerate(messages):
            text = m["content"].lower()
            w = 1.0 + self.recency * i / max(n, 1) * 4
            for k, c in enumerate(candidates):
                kws = c.keywords or [w for w in re.findall(r"\w+", c.text.lower()) if len(w) > 3]
                hits = sum(text.count(kw.lower()) for kw in kws)
                out[k] += w * min(hits, 3)
        return self.beta * out


# --------------------------------------------------------------------------- real
PROBE_EN = "Based only on the conversation above, what is the correct final answer? Reply with the answer only."


class HFForwardScorer(ForwardScorer):
    """Real forward: log P(candidate | conversation + probe) from a causal LM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
        probe: str = PROBE_EN,
        length_norm: str = "sum",   # "sum" or "mean" log-prob over candidate tokens
        max_context_tokens: int = 3000,
        dtype=None,
    ):
        from .models import load_language_model
        dtype_name = str(dtype).removeprefix('torch.') if dtype is not None else 'float32'
        model, tokenizer = load_language_model(model_name, device=device, dtype=dtype_name)
        self._set_loaded(model, tokenizer, probe, length_norm, max_context_tokens)

    def _set_loaded(self, model, tokenizer, probe, length_norm, max_context_tokens):
        import torch
        self.torch, self.model, self.tok = torch, model, tokenizer
        self.device = str(next(model.parameters()).device)
        self.probe, self.length_norm = probe, length_norm
        self.max_context_tokens = max_context_tokens

    @classmethod
    def from_loaded_model(cls, model, tokenizer, *, probe=PROBE_EN, length_norm='sum',
                          max_context_tokens=3000):
        """Share an already prepared model/tokenizer without another load or cast."""
        forward = cls.__new__(cls)
        forward._set_loaded(model, tokenizer, probe, length_norm, max_context_tokens)
        return forward

    def _prompt_ids(self, messages: list[Message]) -> list[int]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        msgs.append({"role": "user", "content": self.probe})
        if getattr(self.tok, "chat_template", None):
            try:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return ids[-self.max_context_tokens:]  # keep the most recent context

    def scores(self, messages, candidates):
        """Read the context once (KV cache), then score each candidate's own tokens.

        Logits are computed only where needed, never for every context position,
        so memory stays small even for long WildChat conversations.
        """
        torch = self.torch
        F = torch.nn.functional
        base = getattr(self.model, self.model.base_model_prefix)  # transformer without the LM head
        head = self.model.get_output_embeddings()
        prompt = torch.tensor([self._prompt_ids(messages)], device=self.device)
        cand_ids = [self.tok(c.text, add_special_tokens=False)["input_ids"] for c in candidates]
        out = np.full(len(candidates), -1e9)
        with torch.no_grad():
            ctx = base(input_ids=prompt, use_cache=True)
            past = ctx.past_key_values
            # distribution of the first answer token, shared by all candidates
            first = F.log_softmax(head(ctx.last_hidden_state[:, -1]).float(), dim=-1)[0]
            for k, c in enumerate(cand_ids):
                if not c:
                    continue
                lp = first[c[0]].item()
                if len(c) > 1:
                    if hasattr(past, "crop"):
                        cache = past                      # DynamicCache: extend, then crop back
                    else:
                        import copy
                        cache = copy.deepcopy(past)       # legacy tuple cache
                    step = base(input_ids=torch.tensor([c[:-1]], device=self.device),
                                past_key_values=cache, use_cache=True)
                    logp = F.log_softmax(head(step.last_hidden_state).float(), dim=-1)[0]
                    rows = torch.arange(len(c) - 1, device=logp.device)
                    lp += logp[rows, torch.tensor(c[1:], device=logp.device)].sum().item()
                    if hasattr(past, "crop"):
                        past.crop(-(len(c) - 1))  # remove only added candidate-prefix tokens
                out[k] = lp / len(c) if self.length_norm == "mean" else lp
        return out



def analyze(
    messages: list[Message],
    candidates: list[Candidate],
    z_idx: int,
    forward: ForwardScorer,
):
    """Return user-turn UIG only; the initial task has no influence score.

    Candidate scoring and normalization are unchanged. Only the two prefixes
    around each subsequent user message are evaluated.
    """
    import pandas as pd
    rows = []
    for k, message in enumerate(messages):
        if message['role'] != 'user':
            continue
        value = None
        if rows:
            before = forward.distribution(messages[:k], candidates)
            after = forward.distribution(messages[:k + 1], candidates)
            value = uig(before, after, z_idx)
        rows.append({'turn': len(rows) + 1, 'forward_bits': value})
    return pd.DataFrame(rows, columns=['turn', 'forward_bits'])


def candidates_for_messages(messages, max_chars=300):
    """Distinct answer prefixes; target indexes the actual final nonempty reply.

    Final-answer reference is a proxy on WildChat, not independently verified gold.
    """
    texts, last = [], None
    for message in messages:
        if message['role'] == 'assistant':
            text = message['content'].strip()[:max_chars]
            if text:
                if text not in texts:
                    texts.append(text)
                last = texts.index(text)
    return [Candidate(text=text) for text in texts], last


def reference_forward_scores(forward, messages, candidates):
    """Short full-forward oracle for checking KV-cache scoring before a real run."""
    torch = forward.torch
    prompt = forward._prompt_ids(messages)
    scores = []
    with torch.no_grad():
        for candidate in candidates:
            tokens = forward.tok(candidate.text, add_special_tokens=False)['input_ids']
            if not tokens:
                raise ValueError('ForwardScorer candidate has no tokens')
            ids = torch.tensor([prompt + tokens], device=forward.device)
            logits = forward.model(input_ids=ids, use_cache=False).logits.float()
            logp = torch.log_softmax(logits[0, len(prompt) - 1:-1], dim=-1)
            indices = torch.tensor(tokens, device=logp.device)
            score = logp[torch.arange(len(tokens), device=logp.device), indices].sum().item()
            scores.append(score / len(tokens) if forward.length_norm == 'mean' else score)
    return np.array(scores)


def validate_forward(forward):
    messages = [{'role': 'user', 'content': 'Choose a short answer: A or B C.'}]
    candidates = [Candidate('A'), Candidate('B C')]
    fast = forward.scores(messages, candidates)
    reference = reference_forward_scores(forward, messages, candidates)
    reversed_scores = forward.scores(messages, candidates[::-1])[::-1]
    np.testing.assert_allclose(fast, reference, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(fast, reversed_scores, rtol=1e-4, atol=1e-4)
    return {'passed': True, 'atol': 1e-4, 'rtol': 1e-4,
            'max_abs_error': float(np.max(np.abs(fast - reference))),
            'candidate_order_checked': True, 'fast': fast.tolist(), 'reference': reference.tolist()}


class NonFiniteScores(ValueError):
    def __init__(self, conversation_id):
        self.conversation_id = conversation_id
        super().__init__(f'Non-finite forward log probabilities for conversation {conversation_id}')


def checked_analyze(messages, candidates, target, forward, conversation_id):
    """Check each forward score vector before downstream metric calculations."""
    original = forward.scores
    def checked(*args, **kwargs):
        values = original(*args, **kwargs)
        if not np.isfinite(values).all():
            raise NonFiniteScores(conversation_id)
        return values
    forward.scores = checked
    try:
        return analyze(messages, candidates, target, forward)
    finally:
        forward.scores = original


def check_cache(argv=None) -> int:
    import argparse
    from contextlib import redirect_stdout, redirect_stderr
    import io
    from .models import cached_snapshot
    MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
    REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--length-norm', choices=('sum', 'mean'), default='mean')
    args = parser.parse_args(argv)
    messages = [
        {'role': 'user', 'content': 'Choose a short description of the sky.'},
        {'role': 'assistant', 'content': 'Consider a clear day or a cloudy night.'},
    ]
    texts = ['The clear blue sky above us.', 'A dark cloudy sky at night.']
    max_difference = None
    error = None
    probe = ''
    # Suppress library progress/model descriptions and avoid accidental prompt echoes.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            import numpy as np
            import torch
            if args.device == 'mps' and not torch.backends.mps.is_available():
                raise RuntimeError('MPS is not available in this process')
            if args.device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA is not available in this process')
            torch.manual_seed(0)
            path = cached_snapshot(MODEL, REVISION)
            forward = HFForwardScorer(path, device=args.device, length_norm=args.length_norm,
                                  max_context_tokens=256)
            forward.model.to(dtype=torch.float32)
            probe = forward.probe
            candidates = [Candidate(text) for text in texts]
            lengths = [len(forward.tok(c.text, add_special_tokens=False)['input_ids']) for c in candidates]
            if len(lengths) != 2 or min(lengths) < 3:
                raise ValueError('Diagnostic requires exactly two candidates with at least three tokens each')
            scores = forward.scores(messages, candidates)
            reference = reference_forward_scores(forward, messages, candidates)
            max_difference = float(np.max(np.abs(scores - reference)))
            if not np.isfinite(scores).all() or not np.isfinite(reference).all():
                raise ValueError('Non-finite scores in cached or reference calculation')
            np.testing.assert_allclose(scores, reference, rtol=1e-4, atol=1e-4)
            # A separate context call must also be independent of candidate order.
            reversed_scores = forward.scores(messages, candidates[::-1])[::-1]
            np.testing.assert_allclose(scores, reversed_scores, rtol=1e-4, atol=1e-4)
        except Exception as exc:
            message = str(exc)
            for text in [probe, *texts, *(m['content'] for m in messages)]:
                if text:
                    message = message.replace(text, '[redacted]')
            message = ' '.join(message.split())[:600]
            error = f'{type(exc).__name__}: {message}'
    if error is None:
        print('HFForwardScorer multi-token scoring: OK')
    else:
        print(f'FAILED: {error}')
    print('Max abs difference (cached vs full forward): ' + (
        f'{max_difference:.8g}' if max_difference is not None else 'not computed (scoring/setup failed)'))
    print(f'Reference tolerance: rtol=atol=1e-4; length_norm={args.length_norm}; device={args.device}; dtype=float32')
    return 1 if error else 0

