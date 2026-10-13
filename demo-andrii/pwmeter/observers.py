"""Observers: frozen models giving P(candidate answer | conversation)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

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

    temperature: float = 1.0  # set by calibrate.fit_temperature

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
                hits = sum(text.count(kw.lower()) for kw in c.keywords)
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
        batch_size: int = 8,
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
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.probe = probe
        self.length_norm = length_norm
        self.max_context_tokens = max_context_tokens
        self.batch_size = batch_size

    def _prompt_ids(self, messages: list[Message]) -> list[int]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        msgs.append({"role": "user", "content": self.probe})
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return ids[-self.max_context_tokens:]  # keep the most recent context

    def scores(self, messages, candidates):
        torch = self.torch
        prompt = self._prompt_ids(messages)
        cand_ids = [self.tok(c.text, add_special_tokens=False)["input_ids"] for c in candidates]
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out = np.zeros(len(candidates))
        for s in range(0, len(candidates), self.batch_size):
            chunk = cand_ids[s:s + self.batch_size]
            seqs = [prompt + c for c in chunk]
            L = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), L), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for i, x in enumerate(seqs):
                ids[i, :len(x)] = torch.tensor(x)
                att[i, :len(x)] = 1
            with torch.no_grad():
                logits = self.model(input_ids=ids.to(self.device),
                                    attention_mask=att.to(self.device)).logits.float()
            logp = torch.log_softmax(logits, dim=-1).cpu()
            for i, c in enumerate(chunk):
                start = len(prompt)
                # token at position j is predicted by logits at j-1
                lp = sum(logp[i, j - 1, ids[i, j]].item() for j in range(start, start + len(c)))
                out[s + i] = lp / len(c) if self.length_norm == "mean" else lp
        return out
