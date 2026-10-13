"""Per-user-turn analysis: states S0 -> S1 (after user) -> S2 (after model), chain rule."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .observers import Candidate, Message, Observer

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
    ordinal: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Return (per-user-turn table, conversation summary)."""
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

        u = M.uig(s0, s1, z_idx)
        # The first user message defines the task: "before" it the observer has
        # only an arbitrary prior, so repair/corruption there is meaningless.
        is_task = len(rows) == 0
        out = "task" if is_task else M.outcome(s0, s1, z_idx)
        tw = M.token_waste_ratio(m["content"], user_history)
        max_sim = max((M.indel_similarity(m["content"], h) for h in user_history), default=0.0)
        model_err_before = M.wrong_top1(s0, z_idx)

        rows.append({
            "turn": len(rows) + 1,
            "user_text": m["content"][:80],
            "H_before": M.entropy(s0),
            "H_after_user": M.entropy(s1),
            "H_after_model": M.entropy(s2),
            "IGT_user_bits": M.igt(s0, s1),           # chain rule, user term
            "IGT_model_bits": M.igt(s1, s2),          # chain rule, model term
            "UIG_bits": u,                            # toward correct z*
            "KL_shift_bits": M.kl(s1, s0),            # EVINCE: how much user moved model
            "JS_shift": M.js(s0, s1),
            **({"WD_shift": M.wasserstein_ordinal(s0, s1)} if ordinal else {}),
            "P_correct_after": float(s1[z_idx]),
            "top1_after_user": names[int(np.argmax(s1))],
            "top1_after_model": names[int(np.argmax(s2))],
            "outcome": out,
            "TWR": tw["twr"],
            "max_sim_prev_user": max_sim,
            # model's own answer pushed it AWAY from z* (Quantifying: negative gain)
            "model_misinfo_event": has_answer and M.uig(s1, s2, z_idx) <= -INFO_BITS,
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
        "initial_correct": M.is_top1(initial, z_idx),
        "final_correct": M.is_top1(final, z_idx),
        "labels": df["label"].value_counts().to_dict() if len(df) else {},
        "_states": states,
    }
    return df, summary
