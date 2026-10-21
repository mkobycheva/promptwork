"""Combined pipeline: Mariia's semantic gain (how much is new) + Andrii's UIG (does it help).

    python combined.py                              # toy embedder + toy observer, instant
    python combined.py --real                       # neural embedder + LLM observer
    python combined.py --real --jsonl data/wildchat.jsonl --limit 200 --screen-top 20

Stages: 1 load -> 2 screen (semantic gain, all turns) -> 3 judge (UIG, top conversations) -> 4 combine.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # Mariia's `promptwork` package at the repo root

from promptwork import HashingEmbedder, IGConfig, score_dialogue  # noqa: E402
from pwmeter import Candidate, KeywordObserver, analyze  # noqa: E402
from pwmeter.analyze import INFO_BITS  # noqa: E402
from pwmeter.wildchat import CORRECTION_HINTS, candidates_from_conversation  # noqa: E402

OUT = ROOT / "results_combined"
NATS_TO_BITS = 1 / math.log(2)
SEM_LOW = 0.75  # bits per chunk; below = little new content (placeholder, calibrate on labels)


# ------------------------------------------------------------------ 1. load
def load_scenarios():
    for sc in json.loads((ROOT / "data" / "scenarios.json").read_text()):
        yield {"id": sc["name"], "language": "", "messages": sc["messages"],
               "candidates": [Candidate(**c) for c in sc["candidates"]], "z": sc["correct"]}


def load_jsonl(path, limit, language=None):
    """Rows from Mariia's prepare_wildchat.py: {conversation_hash, language, turns}."""
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if language and row.get("language") != language:
                continue
            msgs = [t for t in row["turns"] if t["role"] in ("user", "assistant") and (t["content"] or "").strip()]
            cands, z = candidates_from_conversation(msgs)
            if len(cands) < 2:
                continue  # need at least two assistant versions to compare
            yield {"id": row["conversation_hash"][:12], "language": row.get("language", ""),
                   "messages": msgs, "candidates": cands, "z": z}
            n += 1
            if n >= limit:
                return


# ------------------------------------------------------------------ 2. screen
def semantic_gain(conv, embedder, config):
    """Per user message: Mariia's Gaussian IG (bits) and bits per active chunk."""
    res = score_dialogue(conv["messages"], embedder, config)
    out = {}
    for t in res.turns:
        if t.role == "user":
            bits = t.ig * NATS_TO_BITS
            out[t.index] = (bits, bits / max(t.n_active_chunks, 1))
    return out


def screen_score(conv, sem):
    """Conversation priority for the expensive judge: new content + correction cues."""
    users = [k for k, m in enumerate(conv["messages"]) if m["role"] == "user"][1:]  # skip TASK
    gain = sum(sem.get(k, (0, 0))[0] for k in users)
    cues = sum(bool(CORRECTION_HINTS.search(conv["messages"][k]["content"])) for k in users)
    return gain + 2.0 * cues


# ------------------------------------------------------------------ 4. combine
def combined_label(row) -> str:
    """Two axes: amount of new content (semantic) x direction (UIG)."""
    if row["label"] == "TASK":
        return "TASK"
    if row["outcome"] in ("repair", "corruption"):
        return row["outcome"].upper()
    novel = row["sem_bits_per_chunk"] >= SEM_LOW and row["TWR"] < 0.5
    if row["UIG_bits"] >= INFO_BITS:
        return "INFORMATIVE" if novel else "RESTATEMENT"
    if row["UIG_bits"] <= -INFO_BITS:
        return "MISLEADING"
    if novel:
        return "NEW_BUT_NO_EFFECT"  # new content the answer did not need (side request, topic change)
    return "FILLER" if row["label"] == "FILLER" else "REPETITION"


def plot(df):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    d = df[df["combined_label"] != "TASK"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for lab, g in d.groupby("combined_label"):
        ax.scatter(g["sem_bits_per_chunk"], g["UIG_bits"], label=lab, s=45, alpha=.8)
    ax.axhline(INFO_BITS, color="grey", lw=.7, ls="--")
    ax.axhline(-INFO_BITS, color="grey", lw=.7, ls="--")
    ax.axvline(SEM_LOW, color="grey", lw=.7, ls="--")
    ax.set_xlabel("semantic gain per chunk (bits)  - Mariia: how much is new")
    ax.set_ylabel("UIG (bits)  - Andrii: does it move toward the answer")
    ax.set_title("User turns: amount of new content x direction")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "quadrants.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="neural embedder + LLM observer")
    ap.add_argument("--observer-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--embed-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    help="Mariia's default is Qwen/Qwen3-Embedding-0.6B (needs transformers>=4.51)")
    ap.add_argument("--jsonl", help="WildChat JSONL from examples/prepare_wildchat.py")
    ap.add_argument("--language", help="e.g. English, Ukrainian")
    ap.add_argument("--limit", type=int, default=200, help="conversations to screen")
    ap.add_argument("--screen-top", type=int, default=20, help="conversations sent to the observer")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.real:
        from promptwork import SentenceTransformerEmbedder
        from pwmeter import HFObserver
        embedder = SentenceTransformerEmbedder(args.embed_model)
        observer = HFObserver(args.observer_model)
        if args.jsonl:
            observer.length_norm = "mean"
    else:
        embedder, observer = HashingEmbedder(), KeywordObserver()
        print("toy mode: HashingEmbedder + KeywordObserver (numbers only show the pipeline runs)")
    config = IGConfig()  # Mariia's default: both roles update one shared state

    # 1-2. load and screen everything
    convs = list(load_jsonl(args.jsonl, args.limit, args.language)) if args.jsonl else list(load_scenarios())
    for c in convs:
        c["sem"] = semantic_gain(c, embedder, config)
        c["priority"] = screen_score(c, c["sem"])
    chosen = sorted(convs, key=lambda c: -c["priority"])[:args.screen_top] if args.jsonl else convs
    print(f"screened {len(convs)} conversations, judging {len(chosen)}")

    # 3. judge the chosen ones
    rows, init, final = [], [], []
    for c in chosen:
        df, summ = analyze(c["messages"], c["candidates"], c["z"], observer)
        summ.pop("_states")
        user_idx = [k for k, m in enumerate(c["messages"]) if m["role"] == "user"]
        df["sem_bits"] = [c["sem"].get(k, (0.0, 0.0))[0] for k in user_idx]
        df["sem_bits_per_chunk"] = [c["sem"].get(k, (0.0, 0.0))[1] for k in user_idx]
        df.insert(0, "conversation", c["id"])
        df.insert(1, "language", c["language"])
        rows.append(df)
        init.append(summ["initial_correct"])
        final.append(summ["final_correct"])

    # 4. combine
    df = pd.concat(rows, ignore_index=True)
    df["combined_label"] = df.apply(combined_label, axis=1)
    cols = ["conversation", "turn", "combined_label", "sem_bits", "sem_bits_per_chunk", "UIG_bits",
            "KL_shift_bits", "TWR", "user_text"]
    with pd.option_context("display.width", 220, "display.max_colwidth", 50,
                           "display.float_format", "{:.2f}".format):
        print(df[cols].to_string(index=False))
    work = df[df["combined_label"] != "TASK"]
    print("\nlabels:", work["combined_label"].value_counts().to_dict())
    if len(work) > 2:
        rho = work[["sem_bits", "UIG_bits"]].corr(method="spearman").iloc[0, 1]
        print(f"Spearman(semantic gain, UIG) = {rho:.2f}  (low = the two axes measure different things)")
    if not args.jsonl:
        from pwmeter.metrics import delta_acc
        print("repair - corruption:", {k: round(v, 3) if isinstance(v, float) else v
                                       for k, v in delta_acc(init, final).items()})
    df.to_csv(OUT / "combined_turns.csv", index=False)
    plot(df)
    print(f"\nsaved to {OUT}/ (combined_turns.csv, quadrants.png)")


if __name__ == "__main__":
    main()
