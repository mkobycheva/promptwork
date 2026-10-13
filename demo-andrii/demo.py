"""PromptWork Meter demo. Usage: python demo.py [--hf] [--model NAME] [--wildchat N]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pwmeter import Candidate, KeywordObserver, analyze, metrics

ROOT = Path(__file__).parent
OUT = ROOT / "results"

SHOW = ["turn", "label", "UIG_bits", "IGT_user_bits", "IGT_model_bits", "KL_shift_bits",
        "P_correct_after", "TWR", "top1_after_user", "user_text"]


def plot(name: str, states, cand_names, z_idx, df):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ent = [metrics.entropy(s) for s in states]
    pz = [s[z_idx] for s in states]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(ent, marker="o", label="entropy H (bits)")
    ax[0].plot(pz, marker="s", label=f"P(z*) = P({cand_names[z_idx]})")
    ax[0].set_xticks(range(len(states)))
    ax[0].set_xlabel("messages seen")
    ax[0].set_title("Observer belief over the conversation")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    ax[1].bar(df["turn"].astype(str), df["UIG_bits"],
              color=["#2a9d8f" if v >= 0 else "#e76f51" for v in df["UIG_bits"]])
    for i, (v, lab) in enumerate(zip(df["UIG_bits"], df["label"])):
        ax[1].text(i, v, lab, ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].margins(y=0.25)
    ax[1].set_xlabel("user turn")
    ax[1].set_title("User information gain toward z* (bits)")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def run_one(name, messages, cands, z_idx, observer):
    df, summ = analyze(messages, cands, z_idx, observer)
    states = summ.pop("_states")
    print(f"\n=== {name} ===")
    with pd.option_context("display.width", 200, "display.max_colwidth", 45,
                           "display.float_format", "{:.2f}".format):
        print(df[SHOW].to_string(index=False))
    print("summary:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ.items()})
    df.insert(0, "conversation", name)
    df.to_csv(OUT / f"{name}.csv", index=False)
    plot(name, states, [c.text for c in cands], z_idx, df)
    return df, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true", help="use a real LLM observer")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--wildchat", type=int, default=0, help="analyse N WildChat conversations")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.hf:
        from pwmeter import HFObserver
        observer = HFObserver(args.model)
        print(f"observer: {args.model} on {observer.device}")
    else:
        observer = KeywordObserver()
        print("observer: toy KeywordObserver (use --hf for real bits)")

    all_rows, initial, final = [], [], []

    if args.wildchat:
        from pwmeter.wildchat import candidates_from_conversation, iter_wildchat
        if args.hf:
            observer.length_norm = "mean"  # long candidates: compare per-token log-prob
        for i, conv in enumerate(iter_wildchat(limit=args.wildchat)):
            cands, z = candidates_from_conversation(conv["messages"])
            if len(cands) < 2:
                continue
            df, s = run_one(f"wildchat_{i}", conv["messages"], cands, z, observer)
            all_rows.append(df)
    else:
        for sc in json.loads((ROOT / "data" / "scenarios.json").read_text()):
            cands = [Candidate(**c) for c in sc["candidates"]]
            df, s = run_one(sc["name"], sc["messages"], cands, sc["correct"], observer)
            all_rows.append(df)
            initial.append(s["initial_correct"])
            final.append(s["final_correct"])

    if all_rows:
        pd.concat(all_rows).to_csv(OUT / "all_turns.csv", index=False)
    if initial:
        print("\n=== dataset level: repair - corruption (EVINCE) ===")
        print({k: round(v, 3) if isinstance(v, float) else v
               for k, v in metrics.delta_acc(initial, final).items()})
    print(f"\nsaved to {OUT}/")


if __name__ == "__main__":
    main()
