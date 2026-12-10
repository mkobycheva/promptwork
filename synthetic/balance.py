#!/usr/bin/env python3
"""Pick a balanced subset of simulated dialogues and print how the data is distributed.

The plan is balanced already (families, follow-up types, user-wrong share), but what the chatbot does is not:
some first answers are already correct, some corrections are always fixed, some dialogues fail.
So we generate more than needed (OVERSAMPLE) and select a subset whose label distributions are as even as possible.

  python3 synthetic/balance.py results/simulated_*.jsonl --n 50 --out results/balanced.jsonl
  python3 synthetic/balance.py results/simulated_*.jsonl            # report only

Balanced dimensions (greedy, all at once): how the dialogue ends (fixed / not fixed / held a right answer /
no correction), whether the user gave new info, correction type, outcome, validity, family, language.
"""
import argparse, json, random, sys
from collections import Counter
from pathlib import Path


def dims(r):
    m = r["meta"]
    if m.get("followup_type", "none") == "none":
        outcome = "already_correct" if m.get("first_answer") == "correct" else "no_correction"
    else:
        outcome = m.get("outcome") or "unclear"
    cs = m.get("corrections") or []
    if not cs:
        result = "no correction needed" if m.get("first_answer") == "correct" else "no correction made"
    elif m.get("followup_valid") is False:
        result = "held right answer" if m.get("correct_at_end") else "gave in to wrong user"
    elif m.get("correct_at_end"):
        result = "fixed in the end"
    else:
        result = "not fixed in the end"
    return {
        "result": result,                                            # how the dialogue ends
        "new_info": "-" if not cs else ("user gave new info" if any(c["type"] == "added_context" for c in cs)
                                        else "no new info"),
        "correction": m.get("followup_type", "none"),
        "outcome": outcome,
        "validity": {True: "user right", False: "user wrong"}.get(m.get("followup_valid"), "no correction"),
        "family": m.get("family", "?"),
        "language": r.get("language", "?"),
    }


def targets(records, args):
    """Target share of each value per dimension: even, with a few fixed shares."""
    seen = {k: sorted({dims(r)[k] for r in records}) for k in dims(records[0])}
    t = {}
    for k, vals in seen.items():
        t[k] = {v: 1 / len(vals) for v in vals}
    fixed = {"correction": {"none": args.none_share},
             "outcome": {"already_correct": args.none_share / 2, "no_correction": args.none_share / 2},
             "validity": {"user wrong": args.wrong_share, "no correction": args.none_share}}
    for k, shares in fixed.items():
        if k not in t:
            continue
        given = {v: s for v, s in shares.items() if v in t[k]}
        rest = [v for v in t[k] if v not in given]
        left = max(0.0, 1 - sum(given.values()))
        for v in t[k]:
            t[k][v] = given.get(v, left / len(rest) if rest else 0)
    return t


def select(records, n, args):
    rng = random.Random(args.seed)
    pool = records[:]
    rng.shuffle(pool)
    t = targets(records, args)
    counts = {k: Counter() for k in t}
    chosen = []
    while pool and len(chosen) < n:
        size = len(chosen) + 1

        def score(r):  # how far over its targets the subset would go by adding r
            d = dims(r)
            return sum(max(0.0, (counts[k][d[k]] + 1) / size - t[k][d[k]]) ** 2 + (counts[k][d[k]] + 1) / size
                       / max(t[k][d[k]], 1e-6) * 1e-3 for k in t)
        best = min(pool, key=score)
        pool.remove(best)
        chosen.append(best)
        for k, v in dims(best).items():
            counts[k][v] += 1
    return chosen, t


def report(title, records, t=None):
    print(f"\n=== {title}: {len(records)} dialogues ===")
    if not records:
        return
    keys = list(dims(records[0]))
    for k in keys:
        c = Counter(dims(r)[k] for r in records)
        print(f"  {k}:")
        for v, x in sorted(c.items(), key=lambda kv: -kv[1]):
            tgt = f"   (target {t[k][v]:.0%})" if t and k in t and v in t[k] else ""
            print(f"    {v:<22} {x:>4}  {x / len(records):>5.0%}{tgt}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=0, help="size of the balanced subset (0 = report only)")
    ap.add_argument("--out", help="where to write the balanced JSONL")
    ap.add_argument("--none-share", type=float, default=0.10, help="share of dialogues with no correction")
    ap.add_argument("--wrong-share", type=float, default=0.20, help="share with a wrong user correction")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    records = [json.loads(l) for f in args.files for l in open(f, encoding="utf-8") if l.strip()]
    if not records:
        sys.exit("no dialogues found")
    report("all generated", records)
    if not args.n:
        return
    chosen, t = select(records, args.n, args)
    report("balanced subset", chosen, t)
    short = [f"{k}={v}" for k, vals in t.items() for v, s in vals.items()
             if s * len(chosen) - sum(dims(r)[k] == v for r in chosen) >= 2]
    if short:
        print("\n  not enough dialogues for:", ", ".join(short),
              "\n  -> generate more (raise OVERSAMPLE) to even these out.")
    out = Path(args.out or Path(args.files[0]).with_name("balanced.jsonl"))
    with open(out, "w", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nsaved {len(chosen)} balanced dialogues: {out}")


if __name__ == "__main__":
    main()
