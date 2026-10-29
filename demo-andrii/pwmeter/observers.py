"""Observers: frozen models giving P(candidate answer | conversation)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import re

import numpy as np

Message = dict  # {"role": "user" | "assistant", "content": str}


@dataclass
class Candidate:
    text: str                       # what the LLM observer scores
    keywords: Sequence[str] = ()    # only used by KeywordObserver


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(x, float) / max(temperature, 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Observer:
    """Base class. Subclasses implement `scores` (unnormalised log-scores)."""

    temperature: float = 1.0  # fixed scoring temperature

    def scores(self, messages: list[Message], candidates: list[Candidate]) -> np.ndarray:
        raise NotImplementedError

    def distribution(self, messages: list[Message], candidates: list[Candidate]) -> np.ndarray:
        return softmax(self.scores(messages, candidates), self.temperature)


# --------------------------------------------------------------------------- toy
class KeywordObserver(Observer):
    """Toy observer: keyword hits with recency weighting. Smoke tests only."""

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


class HFObserver(Observer):
    """Real observer: log P(candidate | conversation + probe) from a causal LM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
        probe: str = PROBE_EN,
        length_norm: str = "sum",   # "sum" or "mean" log-prob over candidate tokens
        max_context_tokens: int = 3000,
        dtype=None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kwargs = {'torch_dtype': dtype} if dtype is not None else {}
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(device).eval()
        self.probe = probe
        self.length_norm = length_norm
        self.max_context_tokens = max_context_tokens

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
