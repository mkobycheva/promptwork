"""Reproducible combined pilot: local JSONL -> sample -> sem_bits -> selected UIG.

    python combined.py                         # all toy scenarios, new run directory
    python combined.py --config ../configs/combined_pilot.json   # same sample, toy models
    python combined.py --config ../configs/combined_pilot.json --real  # cached models only
    python combined.py --config ../configs/combined_pilot.json --real --select random --screen-top 2

--limit is a per-language random sample from ALL eligible rows, not the first N.
One explicit language per JSONL run. Scenario mode always judges all scenarios.
length_norm=mean is shared by both formats; UIG uses its induced candidate
probabilities. WildChat's last assistant answer is a proxy, not verified truth.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import platform
import traceback
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # Mariia's `promptwork` package at the repo root

from promptwork import HashingEmbedder, IGConfig, score_dialogue  # noqa: E402
from promptwork.observer import Candidate, KeywordObserver, analyze  # noqa: E402
from promptwork.observer import INFO_BITS  # noqa: E402
from combined_support import (select_jsonl, sha256_file, write_json, source_provenance,
                              versions, real_models, AuditedEmbedder, checked_analyze,
                              HS_COLUMNS, hindsight_for_judged, hindsight_summary, rank_correlation)  # noqa: E402

NATS_TO_BITS = 1 / math.log(2)


# ------------------------------------------------------------------ 1. load
from promptwork.loaders.fixtures import load_fixtures
from importlib.resources import files


def load_scenarios():
    for sc in load_fixtures():
        if 'candidates' in sc:
            yield {"id": sc["id"], "language": sc["language"], "messages": sc["turns"],
                   "candidates": [Candidate(**c) for c in sc["candidates"]], "z": sc["correct"],
                   "target_source": "scenario_gold"}


# ------------------------------------------------------------------ 2. screen
def semantic_gain(conv, embedder, config):
    """Return message index -> user-turn Gaussian IG in bits."""
    res = score_dialogue(conv["messages"], embedder, config)
    return {t.index: t.ig * NATS_TO_BITS for t in res.turns if t.role == "user"}


def screen_score(conv, sem):
    """Priority: total user sem_bits excluding the first user message."""
    users = [k for k, m in enumerate(conv["messages"]) if m["role"] == "user"][1:]
    return sum(sem.get(k, 0.0) for k in users)


# ------------------------------------------------------------------ 4. combine
def combined_label(row, sem_low) -> str:
    """Two axes: amount of new content (semantic) x direction (UIG)."""
    if row["label"] == "TASK":
        return "TASK"
    if row["outcome"] in ("repair", "corruption"):
        return row["outcome"].upper()
    novel = (row["sem_bits"] >= sem_low) and (row["TWR"] < 0.5)
    if row["UIG_bits"] >= INFO_BITS:
        return "INFORMATIVE" if novel else "RESTATEMENT"
    if row["UIG_bits"] <= -INFO_BITS:
        return "MISLEADING"
    if novel:
        return "NEW_BUT_NO_EFFECT"  # new content the answer did not need (side request, topic change)
    return "FILLER" if row["label"] == "FILLER" else "REPETITION"


COMBINED_LABELS = tuple(sorted(('TASK','REPAIR','CORRUPTION','INFORMATIVE','RESTATEMENT',
                               'MISLEADING','NEW_BUT_NO_EFFECT','FILLER','REPETITION')))


def _scatter_groups(ax, d, x, y, colors=None):
    for lab, g in d.groupby("combined_label"):
        if colors is None:
            ax.scatter(g[x], g[y], label=lab, s=45, alpha=.8)
        else:
            color = (*colors[lab][:3], .8)
            faces = [(0.,0.,0.,0.) if pd.notna(v) and bool(v) else color for v in g['hs_truncated']]
            ax.scatter(g[x], g[y], label=lab, s=45, facecolors=faces, edgecolors=[color]*len(g))


def _quadrant_panel(ax, d, sem_low, colors=None):
    _scatter_groups(ax,d,'sem_bits','UIG_bits',colors)
    ax.axhline(INFO_BITS, color="grey", lw=.7, ls="--")
    ax.axhline(-INFO_BITS, color="grey", lw=.7, ls="--")
    ax.axvline(sem_low, color="grey", lw=.7, ls="--")
    ax.set_xlabel("semantic gain per user turn (bits)  - Mariia: how much is new")
    ax.set_ylabel("UIG (bits)  - Andrii: does it move toward the answer")
    ax.set_title("User turns: amount of new content x direction")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)


def plot(df, sem_low, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df["combined_label"] != "TASK"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    _quadrant_panel(ax,d,sem_low)
    fig.tight_layout()
    fig.savefig(out_dir / "quadrants.png", dpi=140)
    plt.close(fig)


def plot_three_axes(df, sem_low, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {label:plt.get_cmap('tab10')(i) for i,label in enumerate(COMBINED_LABELS)}
    d = df[df['combined_label']!='TASK']
    fig,axes = plt.subplots(1,3,figsize=(18,5.5))
    _quadrant_panel(axes[0],d,sem_low,colors)
    pairs = [('sem_bits','UIG_bits','Gaussian / UIG'),
             ('sem_bits','hs_mean_abs_A_bits','Gaussian / hindsight'),
             ('UIG_bits','hs_mean_abs_A_bits','UIG / hindsight')]
    for i,(x,y,title) in enumerate(pairs):
        points = d[d[x].notna() & d[y].notna()]
        if i:
            _scatter_groups(axes[i],points,x,y,colors)
            axes[i].set_xlabel('semantic gain per user turn (bits)' if i==1 else 'UIG (bits)')
            axes[i].set_ylabel('hindsight mean absolute advantage (bits)')
            axes[i].grid(alpha=.3)
            for line in ([sem_low] if i==1 else [-INFO_BITS,INFO_BITS]):
                axes[i].axvline(line,color='grey',lw=.7,ls='--')
        rho = rank_correlation(points[x],points[y])
        correlation = f'{rho:.3f}' if rho is not None else 'undefined'
        axes[i].set_title(f'{title}: n={len(points)}, Spearman={correlation}')
        handles = [Line2D([],[],linestyle='',marker='o',color=colors[label],label=label)
                   for label in COMBINED_LABELS]
        axes[i].legend(handles=handles,fontsize=7,ncol=2)
    missing = int(df['hs_mean_abs_A_bits'].isna().sum())
    fig.text(.5,.01,f'User turns without hindsight: {missing}. Hollow markers: truncated interactions.',ha='center')
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(out_dir/'three_axes.png',dpi=140)
    plt.close(fig)


COLUMNS = ["conversation", "language", "turn", "user_text", "sem_bits", "UIG_bits",
           "TWR", "outcome", "label", "combined_label"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="Experiment JSON; CLI flags override it")
    ap.add_argument("--hindsight", action="store_true", help="Measure hindsight on observer-judged conversations only")
    ap.add_argument("--real", action="store_true", help="use cached pinned neural models; no downloads")
    ap.add_argument("--jsonl", help="Prepared local JSONL")
    ap.add_argument("--language", help="One explicit language for JSONL; case-insensitive")
    ap.add_argument("--limit", type=int, default=200, help="Random sample size from ALL eligible language rows")
    ap.add_argument("--min-turns", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--select", choices=("all", "top", "random"), default="random")
    ap.add_argument("--screen-top", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sem-low", type=float, help="Explicit bits threshold; otherwise selected-sample median")
    ap.add_argument("--embed-batch-size", type=int, default=32)
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--embed-revision", default="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
    ap.add_argument("--observer-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--observer-revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--length-norm", choices=("sum", "mean"), default="mean")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32", help="Observer precision; embedding model stays float32")
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--max-context-tokens", type=int, default=3000)
    ap.add_argument("--candidate-max-chars", type=int, default=300)
    ap.add_argument("--run-dir", help="New output directory; default results/combined/<UTC timestamp>")
    ap.add_argument("--no-text", action="store_true", help="Omit user_text in printed/CSV table; selected JSONL retains text")
    preliminary, _ = ap.parse_known_args()
    config = {}
    if preliminary.config:
        config = json.loads(Path(preliminary.config).read_text(encoding="utf-8"))
        allowed = {action.dest for action in ap._actions} | {"input_sha256", "ig_config"}
        if set(config) - allowed:
            ap.error(f"Unknown config keys: {sorted(set(config) - allowed)}")
    ap.set_defaults(**{"input_sha256": None, "ig_config": {}, **config})
    args = ap.parse_args()
    if min(args.embed_batch_size, args.limit, args.screen_top, args.max_seq_length, args.max_context_tokens, args.candidate_max_chars) < 1:
        ap.error("Sample sizes and token/character limits must be positive")
    if not 0 <= args.min_turns <= args.max_turns:
        ap.error("Require 0 <= min-turns <= max-turns")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        ap.error("--temperature must be finite and positive")
    if args.sem_low is not None and not math.isfinite(args.sem_low):
        ap.error("--sem-low must be finite")
    if args.jsonl:
        # Relative experiment paths are consistently relative to the repo root.
        path = Path(args.jsonl)
        args.jsonl = str((path if path.is_absolute() else ROOT.parent / path).resolve())
        if not args.language or args.language.casefold() == "all" or "," in args.language:
            ap.error("JSONL runs need one explicit --language; run other languages separately")
    return args


def run_experiment(args, out_dir, manifest):
    config = IGConfig(**args.ig_config)
    if args.jsonl:
        input_path = Path(args.jsonl)
        checksum = sha256_file(input_path)
        if args.input_sha256 and checksum != args.input_sha256:
            raise ValueError("Input SHA-256 differs from the pinned experiment config")
        convs, counts, languages = select_jsonl(input_path, args.language, args.limit, args.seed,
                                               args.min_turns, args.max_turns, args.candidate_max_chars)
        prep_path = input_path.with_suffix(".manifest.json")
        prep = json.loads(prep_path.read_text()) if prep_path.exists() else None
        if prep and prep.get("output_sha256") != checksum:
            raise ValueError("Input SHA-256 differs from its preparation manifest")
        manifest["input"] = {"path": str(input_path), "sha256": checksum,
                             "preparation_manifest": prep,
                             "preparation_manifest_sha256": sha256_file(prep_path) if prep else None}
        manifest["selection"] = {"counts": counts, "languages": languages,
                                  "rule": "eligible rows -> sorted full hash -> Random(seed:language).sample"}
    else:
        convs = list(load_scenarios())
        input_path = Path(str(files("promptwork.loaders").joinpath("fixtures/scenarios.json")))
        manifest["input"] = {"path": str(input_path), "sha256": sha256_file(input_path)}
        manifest["selection"] = {"rule": "all scenarios; select ignored", "count": len(convs)}
    print(f"Conversations: eligible={counts['eligible'] if args.jsonl else len(convs)} "
          f"loaded={counts['scanned'] if args.jsonl else len(convs)} selected={len(convs)}")
    if not convs:
        raise ValueError("No eligible conversations selected; check language and message filters")
    manifest["ig_config"] = asdict(config)
    (out_dir / "selected_hashes.txt").write_text(
        "".join(f'{c["id"]}\t{c["language"]}\n' for c in convs), encoding="utf-8")
    with (out_dir / "selected_dialogues.jsonl").open("w", encoding="utf-8") as target:
        for c in convs:
            target.write(json.dumps({"conversation_hash": c["id"], "language": c["language"],
                                     "turns": c["messages"]}, ensure_ascii=False) + "\n")
    manifest["selected_input_sha256"] = sha256_file(out_dir / "selected_dialogues.jsonl")
    write_json(out_dir / "run_manifest.json", manifest)
    if args.real:
        base, observer, model_info = real_models(args)
        manifest["models"] = model_info
    else:
        base, observer = HashingEmbedder(), KeywordObserver()
        manifest["models"] = {"embedder": "HashingEmbedder", "observer": "KeywordObserver", "toy": True}
        print("toy mode: HashingEmbedder + KeywordObserver (numbers only show the pipeline runs)")
    embedder = AuditedEmbedder(base, args.max_seq_length)
    for c in convs:
        c["sem"] = semantic_gain(c, embedder, config)
        c["priority"] = screen_score(c, c["sem"])
    nonfirst = [c["sem"][k] for c in convs
                for k in [i for i, m in enumerate(c["messages"]) if m["role"] == "user"][1:]]
    quantiles = np.quantile(nonfirst, [.1, .25, .5, .75, .9]).tolist() if nonfirst else None
    print("sem_bits quantiles (non-first user turns): " + (
        ", ".join(f"{q}%={value:.4f}" for q, value in zip((10, 25, 50, 75, 90), quantiles))
        if quantiles else "10/25/50/75/90 unavailable"))
    sem_low = args.sem_low if args.sem_low is not None else float(np.median(nonfirst)) if nonfirst else 0.0
    manifest["thresholds"] = {"sem_low": sem_low, "source": "explicit" if args.sem_low is not None else
                              "selected_nonfirst_median" if nonfirst else "empty_fallback_zero",
                              "sem_bits_quantiles": quantiles, "INFO_BITS": INFO_BITS, "TWR_novel_max": 0.5}
    print(f"sem_low={sem_low:.6f} bits (explicit)" if args.sem_low is not None else
          f"Temporary sem_low={sem_low:.6f} bits from selected-sample median; uncalibrated.")
    if not args.jsonl or args.select == "all":
        chosen = convs
    elif args.select == "top":
        chosen = sorted(convs, key=lambda c: (-c["priority"], c["id"]))[:args.screen_top]
    else:
        chosen = random.Random(args.seed).sample(convs, min(args.screen_top, len(convs)))
    judged = {c["id"] for c in chosen}
    manifest["judged_hashes"] = [c["id"] for c in chosen]
    screened = [{"conversation": c["id"], "language": c["language"], "turn": turn,
                 "sem_bits": c["sem"][k], "judged": c["id"] in judged}
                for c in convs
                for turn, k in enumerate((i for i, m in enumerate(c["messages"]) if m["role"] == "user"), 1)]
    pd.DataFrame(screened).to_csv(out_dir / "screened_turns.csv", index=False)
    manifest["embedding_norms"] = embedder.stats()
    if args.real and not np.allclose(embedder.norms, 1.0, atol=1e-5):
        raise ValueError("Embedding vectors are not L2-normalized")
    write_json(out_dir / "run_manifest.json", manifest)
    print(f"screened {len(convs)} conversations, judging {len(chosen)}")
    rows, init, final = [], [], []
    with (out_dir / "review.jsonl").open("w", encoding="utf-8") as review:
        for index, c in enumerate(chosen, 1):
            print(f'judging {index}/{len(chosen)}: {c["id"]}', flush=True)
            df, summ = checked_analyze(c["messages"], c["candidates"], c["z"], observer, c["id"])
            states = summ.pop("_states")
            review.write(json.dumps({"conversation": c["id"], "language": c["language"],
                                    "target_source": c["target_source"], "target_index": c["z"],
                                    "candidates": [candidate.text for candidate in c["candidates"]],
                                    "states_after_prefix": [state.tolist() for state in states]},
                                   ensure_ascii=False, allow_nan=False) + "\n")
            review.flush()
            user_idx = [k for k, m in enumerate(c["messages"]) if m["role"] == "user"]
            df["sem_bits"] = [c["sem"][k] for k in user_idx]
            df.insert(0, "conversation", c["id"])
            df.insert(1, "language", c["language"])
            df["combined_label"] = df.apply(lambda row: combined_label(row, sem_low), axis=1)
            if args.no_text:
                df["user_text"] = ""
            rows.append(df[COLUMNS])
            init.append(summ["initial_correct"])
            final.append(summ["final_correct"])
            if not args.hindsight:
                pd.concat(rows, ignore_index=True).to_csv(out_dir / "combined_turns.csv", index=False)
            manifest["completed_hashes"] = [entry["id"] for entry in chosen[:index]]
            write_json(out_dir / "run_manifest.json", manifest)
    df = pd.concat(rows, ignore_index=True)
    if args.hindsight:
        values, hs_info = hindsight_for_judged(chosen, observer, args.real, args.seed)
        for j, name in enumerate(HS_COLUMNS):
            df[name] = [values.get((str(row.conversation),int(row.turn)),[None]*len(HS_COLUMNS))[j]
                        for row in df.itertuples()]
        hs_info['summary'] = hindsight_summary(df)
        models = manifest['models']
        hs_info['runtime'] = {'dtype':args.dtype if args.real else 'fake',
            'device':models.get('observer',{}).get('device') if args.real else 'cpu',
            'gpu_name':models.get('cuda_device'), 'torch':manifest['versions']['torch'],
            'transformers':manifest['versions']['transformers'],
            'observer_model_path':models.get('observer',{}).get('snapshot_path') if args.real else None,
            'embedding_model_path':models.get('embedder',{}).get('snapshot_path') if args.real else None}
        manifest['hindsight'] = hs_info
        write_json(out_dir / 'run_manifest.json', manifest)
        print('Hindsight summary: ' + json.dumps(hs_info['summary'],allow_nan=False))
        print('Hindsight runtime: ' + json.dumps(hs_info['runtime'],allow_nan=False))
    with pd.option_context("display.width", 220, "display.max_colwidth", 50,
                           "display.float_format", "{:.2f}".format):
        print(df.to_string(index=False))
    work = df[df["combined_label"] != "TASK"]
    print("\nlabels:", work["combined_label"].value_counts().to_dict())
    rho = work[["sem_bits", "UIG_bits"]].corr(method="spearman").iloc[0, 1] if len(work) > 2 else float("nan")
    print(f"Spearman(sem_bits, UIG_bits) = {rho:.2f} (rank correlation; a low value alone does not establish complementary axes)")
    manifest["spearman"] = float(rho) if math.isfinite(rho) else None
    if not args.jsonl:
        from promptwork.observer import delta_acc
        print("repair - corruption:", delta_acc(init, final))
    plot(df, sem_low, out_dir)
    if args.hindsight:
        plot_three_axes(df, sem_low, out_dir)
        temporary = out_dir / "combined_turns.tmp"
        df.to_csv(temporary, index=False)
        temporary.replace(out_dir / "combined_turns.csv")
    manifest["artifacts_sha256"] = {p.name: sha256_file(p) for p in out_dir.iterdir()
                                    if p.is_file() and p.name not in ("run_manifest.json", "run.log")}
    print(f"saved to {out_dir}")


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    args = parse_args()
    out_dir = Path(args.run_dir) if args.run_dir else ROOT.parent / "results/combined" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                "parameters": vars(args), "versions": versions(), "platform": platform.platform(),
                "source": source_provenance(), "completed_hashes": [],
                "interpretation": "WildChat target is final assistant proxy; mean scores induce a candidate distribution, not full-answer likelihood"}
    write_json(out_dir / "run_manifest.json", manifest)
    try:
        with (out_dir / "run.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                run_experiment(args, out_dir, manifest)
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        safe = (f'Invalid log probabilities for conversation {exc.conversation_id}'
                if hasattr(exc, 'conversation_id') else type(exc).__name__)
        manifest["error"] = {"type": type(exc).__name__, "message": safe if args.no_text else str(exc)}
        (out_dir / "error.txt").write_text(safe if args.no_text else traceback.format_exc(), encoding="utf-8")
        if args.no_text:
            raise RuntimeError(safe) from None
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out_dir / "run_manifest.json", manifest)


if __name__ == "__main__":
    main()
