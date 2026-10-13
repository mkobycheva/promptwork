"""Information-theoretic metrics, in bits (Quantifying paper, EVINCE, OpenThoughts)."""
from __future__ import annotations

import re
from typing import Sequence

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


def wasserstein_ordinal(p: Sequence[float], q: Sequence[float]) -> float:
    """Earth Mover's Distance for ordered classes (L1 between CDFs)."""
    p, q = _norm(p), _norm(q)
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).sum())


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
