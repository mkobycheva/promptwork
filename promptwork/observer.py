"""Observer-UIG: candidates, distributions, formulas and per-user-turn analysis.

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


# ---------------------------------------------------------------- distributions
def entropy(p: Sequence[float]) -> float:
    """H(P) = -sum p log2 p."""
    p = _norm(p)
    return float(-(p * np.log2(p)).sum())


def kl(p: Sequence[float], q: Sequence[float]) -> float:
    """D_KL(P || Q) = sum p log2(p/q). Smoothed, so q=0 does not blow up."""
    p, q = _norm(p), _norm(q)
    return float((p * np.log2(p / q)).sum())


def js(p: Sequence[float], q: Sequence[float]) -> float:
    """Jensen-Shannon divergence, symmetric, in [0, 1] bits."""
    p, q = _norm(p), _norm(q)
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ---------------------------------------------------------------- information gain
def igt(p_before: Sequence[float], p_after: Sequence[float]) -> float:
    """Information gain of one step = H(before) - H(after)."""
    return entropy(p_before) - entropy(p_after)


def uig(p_before: Sequence[float], p_after: Sequence[float], z_idx: int) -> float:
    """User information gain: log2 P_after(z*) - log2 P_before(z*)."""
    a, b = _norm(p_before), _norm(p_after)
    return float(np.log2(b[z_idx]) - np.log2(a[z_idx]))


# ---------------------------------------------------------------- repair / corruption
def is_top1(p: Sequence[float], z_idx: int, margin: float = 1e-6) -> bool:
    """True only if z* is the UNIQUE most likely answer (a tie is not 'correct')."""
    p = np.asarray(p, float)
    others = np.delete(p, z_idx)
    return bool(len(others) == 0 or p[z_idx] > others.max() + margin)


def wrong_top1(p: Sequence[float], z_idx: int, margin: float = 1e-6) -> bool:
    """True if some OTHER answer is the unique top-1 (a tie = undecided, not wrong)."""
    p = np.asarray(p, float)
    k = int(np.argmax(p))
    return k != z_idx and is_top1(p, k, margin)


def outcome(p_before: Sequence[float], p_after: Sequence[float], z_idx: int) -> str:
    """repair / corruption / kept_correct / decided_correct / wrong_or_undecided."""
    before_ok, before_wrong = is_top1(p_before, z_idx), wrong_top1(p_before, z_idx)
    after_ok = is_top1(p_after, z_idx)
    if before_wrong and after_ok:
        return "repair"
    if before_ok and not after_ok:
        return "corruption"
    if after_ok:
        return "kept_correct" if before_ok else "decided_correct"
    return "wrong_or_undecided"


def delta_acc(initial_correct: Sequence[bool], final_correct: Sequence[bool]) -> dict:
    """EVINCE identity: dAcc = (1-p) r - p f over conversations."""
    i = np.asarray(initial_correct, bool)
    o = np.asarray(final_correct, bool)
    n = len(i)
    if n == 0:
        return {}
    p = i.mean()
    r = (o[~i]).mean() if (~i).any() else 0.0
    f = (~o[i]).mean() if i.any() else 0.0
    return {
        "n": n,
        "p_initial_correct": float(p),
        "r_repair_rate": float(r),
        "f_corruption_rate": float(f),
        "final_acc_identity": float(p * (1 - f) + (1 - p) * r),
        "final_acc_observed": float(o.mean()),
        "delta_acc": float((1 - p) * r - p * f),
    }


# ---------------------------------------------------------------- redundancy
_WORD = re.compile(r"\w+", re.UNICODE)

FILLER = {
    # en
    "please", "thanks", "thank", "you", "ok", "okay", "hi", "hello", "hey", "so",
    "well", "just", "actually", "basically", "like", "um", "uh", "yeah", "sure",
    # uk
    "будь", "ласка", "дякую", "спасибі", "привіт", "ок", "ну", "так", "от",
    "просто", "типу", "взагалі", "добре",
}


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def token_waste_ratio(turn: str, history: Sequence[str], n: int = 3) -> dict:
    """TWR: share of tokens that repeat earlier n-grams or are filler."""
    toks = tokens(turn)
    if not toks:
        return {"twr": 0.0, "repeat_ratio": 0.0, "filler_ratio": 0.0, "n_tokens": 0}
    seen: set[tuple] = set()
    for h in history:
        ht = tokens(h)
        seen.update(tuple(ht[i:i + n]) for i in range(len(ht) - n + 1))
    repeated = np.zeros(len(toks), bool)
    for i in range(len(toks) - n + 1):
        if tuple(toks[i:i + n]) in seen:
            repeated[i:i + n] = True
    filler = np.array([t in FILLER for t in toks])
    wasted = repeated | filler
    return {
        "twr": float(wasted.mean()),
        "repeat_ratio": float(repeated.mean()),
        "filler_ratio": float(filler.mean()),
        "n_tokens": len(toks),
    }


def indel_similarity(a: str, b: str) -> float:
    """OpenThoughts-style similarity: 100 * LCS(a,b) / max(len) on word level."""
    x, y = tokens(a), tokens(b)
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y):
            cur.append(prev[j] + 1 if xi == yj else max(prev[j + 1], cur[j]))
        prev = cur
    return 100.0 * prev[-1] / max(len(x), len(y))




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
        observer = cls.__new__(cls)
        observer._set_loaded(model, tokenizer, probe, length_norm, max_context_tokens)
        return observer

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



# thresholds in bits; tune them on your own labelled data
INFO_BITS = 0.5      # |UIG| above this counts as real information
REPEAT_TWR = 0.5     # user turn with TWR above this counts as repetition


def label_user_turn(uig: float, outcome: str, tw: dict, model_err_before: bool) -> str:
    """Labor type of a user turn (labels listed in README)."""
    if outcome == "repair":
        return "REPAIR"
    if outcome == "corruption":
        return "CORRUPTION"
    repeated = tw["repeat_ratio"] >= REPEAT_TWR
    if uig >= INFO_BITS:
        if repeated:
            return "RESTATEMENT"
        return "CORRECTION" if model_err_before else "INFORMATIVE"
    if uig <= -INFO_BITS:
        return "MISLEADING"
    if repeated:
        return "REPETITION"
    if tw["filler_ratio"] >= 0.5:
        return "FILLER"
    return "LOW_INFO"


def analyze(
    messages: list[Message],
    candidates: list[Candidate],
    z_idx: int,
    observer: Observer,
) -> tuple[pd.DataFrame, dict]:
    """Return (per-user-turn table, conversation summary)."""
    import pandas as pd
    # distribution after every prefix of the conversation (index 0 = empty)
    states = [observer.distribution(messages[:k], candidates) for k in range(len(messages) + 1)]
    names = [c.text for c in candidates]

    rows = []
    user_history: list[str] = []
    for k, m in enumerate(messages):
        if m["role"] != "user":
            continue
        s0, s1 = states[k], states[k + 1]
        has_answer = k + 1 < len(messages) and messages[k + 1]["role"] == "assistant"
        s2 = states[k + 2] if has_answer else s1

        u = uig(s0, s1, z_idx)
        # The first user message defines the task: "before" it the observer has
        # only an arbitrary prior, so repair/corruption there is meaningless.
        is_task = len(rows) == 0
        out = "task" if is_task else outcome(s0, s1, z_idx)
        tw = token_waste_ratio(m["content"], user_history)
        max_sim = max((indel_similarity(m["content"], h) for h in user_history), default=0.0)
        model_err_before = wrong_top1(s0, z_idx)

        rows.append({
            "turn": len(rows) + 1,
            "user_text": m["content"][:80],
            "H_before": entropy(s0),
            "H_after_user": entropy(s1),
            "H_after_model": entropy(s2),
            "IGT_user_bits": igt(s0, s1),           # chain rule, user term
            "IGT_model_bits": igt(s1, s2),          # chain rule, model term
            "UIG_bits": u,                            # toward correct z*
            "KL_shift_bits": kl(s1, s0),            # EVINCE: how much user moved model
            "JS_shift": js(s0, s1),
            "P_correct_after": float(s1[z_idx]),
            "top1_after_user": names[int(np.argmax(s1))],
            "top1_after_model": names[int(np.argmax(s2))],
            "outcome": out,
            "TWR": tw["twr"],
            "max_sim_prev_user": max_sim,
            # model's own answer pushed it AWAY from z* (Quantifying: negative gain)
            "model_misinfo_event": has_answer and uig(s1, s2, z_idx) <= -INFO_BITS,
            "label": "TASK" if is_task else label_user_turn(u, out, tw, model_err_before),
        })
        user_history.append(m["content"])

    df = pd.DataFrame(rows)
    work = df[df["label"] != "TASK"] if len(df) else df  # turns that count as user labor
    first_answer = next((k for k, m in enumerate(messages) if m["role"] == "assistant"), None)
    initial = states[first_answer + 1] if first_answer is not None else states[1]
    final = states[-1]
    summary = {
        "n_user_turns": len(df),
        "n_labor_turns": len(work),
        "total_UIG_bits": float(work["UIG_bits"].clip(lower=0).sum()) if len(work) else 0.0,
        "UIG_bits_per_turn": float(work["UIG_bits"].clip(lower=0).mean()) if len(work) else 0.0,
        "total_IGT_user_bits": float(work["IGT_user_bits"].sum()) if len(work) else 0.0,
        "total_IGT_model_bits": float(work["IGT_model_bits"].sum()) if len(work) else 0.0,
        "mean_user_TWR": float(work["TWR"].mean()) if len(work) else 0.0,
        "initial_correct": is_top1(initial, z_idx),
        "final_correct": is_top1(final, z_idx),
        "labels": df["label"].value_counts().to_dict() if len(df) else {},
        "_states": states,
    }
    return df, summary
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


def reference_observer_scores(observer, messages, candidates):
    """Short full-forward oracle for checking KV-cache scoring before a real run."""
    torch = observer.torch
    prompt = observer._prompt_ids(messages)
    scores = []
    with torch.no_grad():
        for candidate in candidates:
            tokens = observer.tok(candidate.text, add_special_tokens=False)['input_ids']
            if not tokens:
                raise ValueError('Observer candidate has no tokens')
            ids = torch.tensor([prompt + tokens], device=observer.device)
            logits = observer.model(input_ids=ids, use_cache=False).logits.float()
            logp = torch.log_softmax(logits[0, len(prompt) - 1:-1], dim=-1)
            indices = torch.tensor(tokens, device=logp.device)
            score = logp[torch.arange(len(tokens), device=logp.device), indices].sum().item()
            scores.append(score / len(tokens) if observer.length_norm == 'mean' else score)
    return np.array(scores)


def validate_observer(observer):
    messages = [{'role': 'user', 'content': 'Choose a short answer: A or B C.'}]
    candidates = [Candidate('A'), Candidate('B C')]
    fast = observer.scores(messages, candidates)
    reference = reference_observer_scores(observer, messages, candidates)
    reversed_scores = observer.scores(messages, candidates[::-1])[::-1]
    np.testing.assert_allclose(fast, reference, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(fast, reversed_scores, rtol=1e-4, atol=1e-4)
    return {'passed': True, 'atol': 1e-4, 'rtol': 1e-4,
            'max_abs_error': float(np.max(np.abs(fast - reference))),
            'candidate_order_checked': True, 'fast': fast.tolist(), 'reference': reference.tolist()}


class NonFiniteScores(ValueError):
    def __init__(self, conversation_id):
        self.conversation_id = conversation_id
        super().__init__(f'Non-finite observer log probabilities for conversation {conversation_id}')


def checked_analyze(messages, candidates, target, observer, conversation_id):
    """Check each observer score vector before downstream metric calculations."""
    original = observer.scores
    def checked(*args, **kwargs):
        values = original(*args, **kwargs)
        if not np.isfinite(values).all():
            raise NonFiniteScores(conversation_id)
        return values
    observer.scores = checked
    try:
        return analyze(messages, candidates, target, observer)
    finally:
        observer.scores = original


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
            observer = HFObserver(path, device=args.device, length_norm=args.length_norm,
                                  max_context_tokens=256)
            observer.model.to(dtype=torch.float32)
            probe = observer.probe
            candidates = [Candidate(text) for text in texts]
            lengths = [len(observer.tok(c.text, add_special_tokens=False)['input_ids']) for c in candidates]
            if len(lengths) != 2 or min(lengths) < 3:
                raise ValueError('Diagnostic requires exactly two candidates with at least three tokens each')
            scores = observer.scores(messages, candidates)
            reference = reference_observer_scores(observer, messages, candidates)
            max_difference = float(np.max(np.abs(scores - reference)))
            if not np.isfinite(scores).all() or not np.isfinite(reference).all():
                raise ValueError('Non-finite scores in cached or reference calculation')
            np.testing.assert_allclose(scores, reference, rtol=1e-4, atol=1e-4)
            # A separate context call must also be independent of candidate order.
            reversed_scores = observer.scores(messages, candidates[::-1])[::-1]
            np.testing.assert_allclose(scores, reversed_scores, rtol=1e-4, atol=1e-4)
        except Exception as exc:
            message = str(exc)
            for text in [probe, *texts, *(m['content'] for m in messages)]:
                if text:
                    message = message.replace(text, '[redacted]')
            message = ' '.join(message.split())[:600]
            error = f'{type(exc).__name__}: {message}'
    if error is None:
        print('HFObserver multi-token scoring: OK')
    else:
        print(f'FAILED: {error}')
    print('Max abs difference (cached vs full forward): ' + (
        f'{max_difference:.8g}' if max_difference is not None else 'not computed (scoring/setup failed)'))
    print(f'Reference tolerance: rtol=atol=1e-4; length_norm={args.length_norm}; device={args.device}; dtype=float32')
    return 1 if error else 0

