"""Shared file-scoring orchestration; formulas remain in the axis modules.

Use python -m promptwork score --axes gaussian,observer[,hindsight].
--limit is a random eligible sample size, not a prefix. The final assistant
candidate is a reference proxy, not verified truth; default figures and legacy
CSV artifacts retain their original definitions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import platform
import traceback
import time
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
from . import HashingEmbedder, IGConfig, score_dialogue
from .observer import (Candidate, KeywordObserver, HFObserver, analyze, INFO_BITS,
    checked_analyze, validate_observer, reference_observer_scores, NonFiniteScores,
    candidates_for_messages)
from .loaders.selection import select_for_observer as select_jsonl
from .reporting import (sha256_file, write_json, source_provenance, versions, Tee,
    rank_correlation, hindsight_summary, HS_COLUMNS, write_turns, resume_completed)
from .models import cached_snapshot, load_language_model, load_embedder, device_name
from .embedders import AuditedEmbedder
from .plotting import plot, plot_three_axes, _scatter_groups, COMBINED_LABELS
import os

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


COLUMNS = ["conversation", "language", "turn", "user_text", "sem_bits", "UIG_bits",
           "TWR", "outcome", "label", "combined_label"]


def parse_args(argv=None, axes=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="Experiment JSON; CLI flags override it")
    ap.add_argument("--hindsight", action="store_true", help="Measure hindsight on observer-judged conversations only")
    ap.add_argument("--real", action="store_true", help="use cached pinned neural models; no downloads")
    ap.add_argument("--jsonl", "--input", dest="jsonl", help="Prepared local JSONL")
    ap.add_argument("--language", "--languages", dest="language", help="One explicit language for JSONL; case-insensitive")
    ap.add_argument("--limit", "--n-per-language", dest="limit", type=int, default=200, help="Random sample size from ALL eligible language rows")
    ap.add_argument("--min-turns", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--select", choices=("all", "top", "random"), default="random")
    ap.add_argument("--screen-top", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sem-low", type=float, help="Explicit bits threshold; otherwise selected-sample median")
    ap.add_argument("--embed-batch-size", type=int, default=32)
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--embed-revision", default="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
    ap.add_argument("--observer-model", "--model", dest="observer_model", default="Qwen/Qwen2.5-0.5B-Instruct")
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
    ap.add_argument("--toy", action="store_true", help="Use deterministic offline doubles")
    ap.add_argument("--resume", action="store_true", help="Skip a matching completed run")
    preliminary, _ = ap.parse_known_args(argv)
    config = {}
    if preliminary.config:
        config = json.loads(Path(preliminary.config).read_text(encoding="utf-8"))
        allowed = {action.dest for action in ap._actions} | {"input_sha256", "ig_config"}
        if set(config) - allowed:
            ap.error(f"Unknown config keys: {sorted(set(config) - allowed)}")
    ap.set_defaults(**{"input_sha256": None, "ig_config": {}, **config})
    args = ap.parse_args(argv)
    args.axes = list(axes or ('gaussian','observer'))
    if args.hindsight and 'hindsight' not in args.axes:
        args.axes.append('hindsight')
    args.hindsight = 'hindsight' in args.axes
    if args.toy:
        args.real = False
    if args.select == 'top' and 'gaussian' not in args.axes:
        ap.error('--select top requires the Gaussian axis')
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
        args.jsonl = str((path if path.is_absolute() else Path.cwd() / path).resolve())
        if not args.language or args.language.casefold() == "all" or "," in args.language:
            ap.error("JSONL runs need one explicit --language; run other languages separately")
    return args


def run_experiment(args, out_dir, manifest):
    if 'observer' not in args.axes:
        return score_without_observer(args,out_dir,manifest)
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
        base, observer = (HashingEmbedder() if "gaussian" in args.axes else None), KeywordObserver()
        manifest["models"] = {"embedder": "HashingEmbedder", "observer": "KeywordObserver", "toy": True}
        print("toy mode: HashingEmbedder + KeywordObserver (numbers only show the pipeline runs)")
    embedder = AuditedEmbedder(base, args.max_seq_length) if base is not None else None
    for c in convs:
        c["sem"] = (semantic_gain(c, embedder, config) if "gaussian" in args.axes else
                    {i: float("nan") for i,m in enumerate(c["messages"]) if m["role"] == "user"})
        c["priority"] = screen_score(c, c["sem"])
    nonfirst = [c["sem"][k] for c in convs
                for k in [i for i, m in enumerate(c["messages"]) if m["role"] == "user"][1:] if math.isfinite(c["sem"][k])]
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
    manifest["embedding_norms"] = embedder.stats() if embedder is not None else None
    if args.real and embedder is not None and not np.allclose(embedder.norms, 1.0, atol=1e-5):
        raise ValueError("Embedding vectors are not L2-normalized")
    write_json(out_dir / "run_manifest.json", manifest)
    print(f"screened {len(convs)} conversations, judging {len(chosen)}")
    rows, init, final, full_rows = [], [], [], []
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
            df["combined_label"] = (df.apply(lambda row: combined_label(row, sem_low), axis=1)
                                    if "gaussian" in args.axes else df["label"])
            if args.no_text:
                df["user_text"] = ""
            full_rows.extend(df.drop(columns=['user_text','top1_after_user','top1_after_model']).to_dict(orient='records'))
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
            'embedding_model_path':(models.get('embedder') or {}).get('snapshot_path') if args.real else None}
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
    if "gaussian" in args.axes:
        plot(df, sem_low, out_dir)
    if args.hindsight:
        if "gaussian" in args.axes:
            plot_three_axes(df, sem_low, out_dir)
        temporary = out_dir / "combined_turns.tmp"
        df.to_csv(temporary, index=False)
        temporary.replace(out_dir / "combined_turns.csv")
    by_id = {c['id']: c for c in chosen}
    full_lookup = {(r['conversation'],int(r['turn'])):r for r in full_rows}
    canonical = []
    for row in df.to_dict(orient='records'):
        row = {**full_lookup[row['conversation'],int(row['turn'])],**row}
        c = by_id[row['conversation']]
        indices = [i for i,m in enumerate(c['messages']) if m['role']=='user']
        canonical.append({'conversation_id':row['conversation'], 'source':c.get('source','fixture'),
            'language':row['language'], 'msg_index':indices[int(row['turn'])-1],
            'user_turn_no':row['turn'], 'config':'default',
            **{key:(None if pd.isna(value) else value) for key,value in row.items()
               if key not in ('conversation','language','turn','user_text')}})
    write_turns(out_dir,canonical)
    manifest['axes'] = args.axes
    manifest["artifacts_sha256"] = {p.name: sha256_file(p) for p in out_dir.iterdir()
                                    if p.is_file() and p.name not in ("run_manifest.json", "run.log")}
    print(f"saved to {out_dir}")




def main(argv=None, axes=None):
    args = parse_args(argv, axes)
    out_dir = Path(args.run_dir) if args.run_dir else Path.cwd() / "results/combined" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.resume and resume_completed(out_dir,args,args.jsonl):
        return 0
    started = time.monotonic()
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
        manifest["wall_seconds"] = time.monotonic()-started
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out_dir / "run_manifest.json", manifest)




def real_models(args):
    """No downloads here: both model revisions must already be cached."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    device = device_name(args.device)
    embed_path = cached_snapshot(args.embed_model, args.embed_revision) if "gaussian" in getattr(args, "axes", ("gaussian","observer")) else None
    observer_path = cached_snapshot(args.observer_model, args.observer_revision)
    embedder = (load_embedder(embed_path, device=device,
        batch_size=getattr(args, 'embed_batch_size', 32), max_seq_length=args.max_seq_length)
        if embed_path is not None else None)
    model, tokenizer = load_language_model(observer_path, device=device, dtype=args.dtype, seed=args.seed)
    observer = HFObserver.from_loaded_model(model, tokenizer, length_norm=args.length_norm,
                                            max_context_tokens=args.max_context_tokens)
    observer.temperature = args.temperature
    if args.dtype == 'float32':
        preflight = validate_observer(observer)
    else:
        print('Observer preflight skipped for non-float32 weights.')
        preflight = {'skipped': True, 'reason': 'non-float32 weights'}
    return embedder, observer, {
        'embedder': {'repo': args.embed_model, 'revision': args.embed_revision, 'snapshot_path': embed_path,
                     'dtype': str(next(embedder.model.parameters()).dtype), 'device': str(embedder.model.device),
                     'batch_size': getattr(args, 'embed_batch_size', 32),
                     'normalize_embeddings': True, 'max_seq_length': args.max_seq_length,
                     'prompt_name': None} if embedder is not None else None,
        'observer': {'repo': args.observer_model, 'revision': args.observer_revision, 'snapshot_path': observer_path,
                     'dtype': str(next(observer.model.parameters()).dtype), 'device': device,
                     'length_norm': args.length_norm, 'temperature': args.temperature,
                     'max_context_tokens': args.max_context_tokens, 'probe': observer.probe,
                     'tokenizer_class': type(observer.tok).__name__,
                     'chat_template_sha256': hashlib.sha256((observer.tok.chat_template or '').encode()).hexdigest()},
        'observer_preflight': preflight,
        'cuda_device': torch.cuda.get_device_name() if device == 'cuda' else None,
    }


def hindsight_for_judged(conversations, observer, real, seed):
    from promptwork.hindsight import extract_interactions, score_interactions, FakeBackend, HFBackend
    from promptwork.hindsight.scorer import HINDSIGHT_TEMPLATE
    histories = [{'id':c['id'],'source':c.get('source','fixture'),
                  'language':c['language'],'turns':c['messages']} for c in conversations]
    interactions = extract_interactions(histories, k_messages=5)
    backend = HFBackend.from_loaded_model(observer.model, observer.tok) if real else FakeBackend()
    scored, _, diagnostics = score_interactions(interactions, backend, batch_size=1,
                                               null_control=len(conversations)>=2, seed=seed)
    values = {}
    for row in scored:
        null = row.get('mean_abs_A_null')
        specific = row.get('specificity')
        values[row['id'],row['user_turn_no']] = [row['mean_A_bits'],row['mean_abs_A_bits'],
            null/np.log(2) if null is not None else None,
            specific/np.log(2) if specific is not None else None, row['n_tokens'],
            row['prompt_truncated'] or row['response_truncated']]
    return values, {'k_messages':5,'append_eos':True,'max_response_tokens':512,
                    'max_prompt_tokens':2048,'batch_size':1,'seed':seed,
                    'null_control':len(conversations)>=2,'hindsight_template':HINDSIGHT_TEMPLATE,
                    'eos_token':backend.tokenizer.eos_token,**diagnostics}



def score_without_observer(args, out_dir, manifest):
    """Gaussian + hindsight without candidate construction or observer judgments."""
    from .loaders import read_jsonl
    from .loaders.selection import select_dialogues
    from .hindsight import HFBackend, FakeBackend, extract_interactions, score_interactions
    config = IGConfig(**args.ig_config)
    if args.jsonl:
        selected, languages = select_dialogues(args.jsonl,args.language,args.limit,1,args.seed,
                                               args.min_turns,args.max_turns)
        conversations = list(selected)
        checksum = sha256_file(args.jsonl)
        if args.input_sha256 and checksum != args.input_sha256:
            raise ValueError('Input SHA-256 differs from the pinned experiment config')
        manifest['input'] = {'path':args.jsonl,'sha256':checksum}
    else:
        conversations = [{**c,'source':'fixture'} for c in load_fixtures()]
        languages = sorted({c['language'] for c in conversations})
    if not conversations:
        raise ValueError('No conversations selected')
    (out_dir/'selected_hashes.txt').write_text(''.join(f"{c['id']}\t{c['language']}\n" for c in conversations),encoding='utf-8')
    manifest['axes'],manifest['ig_config'] = args.axes,asdict(config)
    manifest['selection'] = {'languages':languages,'selected':len(conversations)}
    if args.real:
        device = device_name(args.device)
        embed_path = cached_snapshot(args.embed_model,args.embed_revision)
        base = load_embedder(embed_path,device=device,batch_size=args.embed_batch_size,
                             max_seq_length=args.max_seq_length)
        path = cached_snapshot(args.observer_model,args.observer_revision)
        model,tokenizer = load_language_model(path,device=device,dtype=args.dtype,seed=args.seed)
        backend = HFBackend.from_loaded_model(model,tokenizer)
        manifest['models'] = {'embedder':{'snapshot_path':embed_path,'batch_size':args.embed_batch_size},
                              'hindsight':{'snapshot_path':path,'dtype':args.dtype,'device':device}}
    else:
        base,backend = HashingEmbedder(),FakeBackend()
        manifest['models'] = {'toy':True}
    embedder = AuditedEmbedder(base,args.max_seq_length)
    canonical = []
    for conversation in conversations:
        user_no=0
        for turn in score_dialogue(conversation['turns'],embedder,config).turns:
            if turn.role != 'user':continue
            user_no+=1
            canonical.append({'conversation_id':conversation['id'],'source':conversation['source'],
                'language':conversation['language'],'msg_index':turn.index,'user_turn_no':user_no,
                'config':'default','sem_bits':turn.ig*NATS_TO_BITS})
    # Both axes score the selected set; no separate candidate-based screening.
    interactions = extract_interactions(conversations,5)
    rows,_,diagnostics = score_interactions(interactions,backend,batch_size=1,
                                           null_control=len(conversations)>=2,seed=args.seed)
    lookup={(r['id'],r['user_turn_no']):r for r in rows}
    for row in canonical:
        hs=lookup.get((row['conversation_id'],row['user_turn_no']))
        if hs:
            row.update(hs_mean_A_bits=hs['mean_A_bits'],hs_mean_abs_A_bits=hs['mean_abs_A_bits'],
                hs_mean_abs_A_null_bits=hs['mean_abs_A_null']*NATS_TO_BITS if hs.get('mean_abs_A_null') is not None else None,
                hs_specificity_bits=hs['specificity']*NATS_TO_BITS if hs.get('specificity') is not None else None,
                hs_n_tokens=hs['n_tokens'],hs_truncated=hs['prompt_truncated'] or hs['response_truncated'])
    write_turns(out_dir,canonical)
    manifest['hindsight'] = diagnostics
    manifest['embedding_norms'] = embedder.stats()
    print(f'Scored {len(conversations)} conversations; {len(canonical)} user turns; {len(rows)} hindsight interactions.')

from collections import Counter, defaultdict
import csv
import subprocess
from .loaders.schema import to_disk
from .loaders.selection import select_rows, select_dialogues as select_conversations

CONFIGS = {f'{state}|{relevance}':IGConfig(state_roles=state,user_relevance=relevance)
           for state in ('both','user_only') for relevance in ('none','first_user','previous_assistant')}
CONFIGS['assistant_only|paper'] = IGConfig(state_roles='assistant_only',keep_short_turns=False)
def version(name):
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


class CachingEmbedder:
    def __init__(self, base):
        self.base, self.cache = base, {}

    def embed(self, texts):
        missing = [text for text in dict.fromkeys(texts) if text not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.base.embed(missing)))
        return np.stack([self.cache[text] for text in texts])


def select_gaussian_dialogues(path, languages='all', n_per_language=25, top_languages=5,
                     seed=42, min_turns=4, max_turns=20):
    """Legacy return shape for the Gaussian runner and existing callers."""
    rows, used = select_conversations(path, languages, n_per_language, top_languages,
                                      seed, min_turns, max_turns)
    return [to_disk(row) for row in rows], used


def gaussian_main(argv=None):
    parser = argparse.ArgumentParser(description='Score local WildChat JSONL by language.')
    parser.add_argument('--input', help='Prepared JSONL; required unless --toy')
    parser.add_argument('--toy', action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--languages', default='all')
    parser.add_argument('--top-languages', type=int, default=5)
    parser.add_argument('--n-per-language', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-turns', type=int, default=4)
    parser.add_argument('--max-turns', type=int, default=20)
    parser.add_argument('--model', default='Qwen/Qwen3-Embedding-0.6B')
    parser.add_argument('--device',choices=('auto','cpu','cuda','mps'),default=None)
    parser.add_argument('--embed-batch-size',type=int,default=32)
    parser.add_argument('--revision',default='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--no-text', action='store_true')
    parser.add_argument('--run-dir', default=None)
    args = parser.parse_args(argv)
    if not args.toy and not args.input:
        parser.error('--input is required unless --toy')
    if args.embed_batch_size < 1 or args.n_per_language < 1 or args.top_languages < 1 or args.max_seq_length < 1 or \
            not 0 <= args.min_turns <= args.max_turns:
        parser.error('Require positive counts/max-seq-length and 0 <= min-turns <= max-turns')
    run_dir = Path(args.run_dir or ('results/' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
    if args.resume and resume_completed(run_dir,args,args.input if not args.toy else None):
        return 0
    started = time.monotonic()
    run_dir.mkdir(parents=True, exist_ok=False)
    if args.toy:
        print('WARNING: HashingEmbedder results are TOY-ONLY and not semantically meaningful.')
        rows = [{'conversation_hash': row['id'], 'language': row['language'],
                 'turns': row['turns']} for row in load_fixtures() if 'candidates' not in row]
        input_path = run_dir / 'toy_input.jsonl'
        input_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    else:
        input_path = Path(args.input)
    selected, languages = select_gaussian_dialogues(input_path, args.languages, args.n_per_language,
                                            args.top_languages, args.seed, args.min_turns, args.max_turns)
    print(f'Selected {len(selected)} dialogues; languages: {languages}')
    snapshot_commit = None
    embedder = None
    if selected:
        if args.toy:
            base = HashingEmbedder()
        else:
            is_local = Path(args.model).expanduser().is_dir()
            model_path = cached_snapshot(args.model,args.revision)
            snapshot_commit = None if is_local else Path(model_path).name
            base = load_embedder(model_path,device=args.device,batch_size=args.embed_batch_size,
                                 max_seq_length=args.max_seq_length)
        embedder = CachingEmbedder(base)
    (run_dir / 'selected_hashes.txt').write_text(
        ''.join(f'{row["conversation_hash"]}\t{row["language"]}\n' for row in selected), encoding='utf-8')
    canonical = []
    summary = defaultdict(lambda: {'count': 0, 'total': 0.0, 'user_ig': 0.0, 'user_chunks': 0, 'silenced': 0})
    norm_count, norm_sum, norm_min, norm_max = 0, 0.0, None, None
    with (run_dir / 'wildchat_scores.csv').open('w', newline='', encoding='utf-8') as df, \
         (run_dir / 'wildchat_turns.csv').open('w', newline='', encoding='utf-8') as tf:
        dialogue_writer, turn_writer = csv.writer(df), csv.writer(tf)
        dialogue_writer.writerow(['conversation_id', 'language', 'n_turns', 'config', 'total', 'user_ig',
                                   'assistant_ig', 'user_share', 'n_user_turns', 'n_assistant_turns'])
        turn_writer.writerow(['conversation_id', 'language', 'config', 'turn_index', 'role', 'n_chunks',
                              'n_active_chunks', 'mean_weight', 'ig', 'cumulative_ig', 'text_prefix'])
        for row in selected:
            conv_id, language, turns = row['conversation_hash'], row['language'], row['turns']
            counts = Counter(turn['role'] for turn in turns)
            for name, config in CONFIGS.items():
                result = score_dialogue(turns, embedder, config)
                by = result.by_role()
                dialogue_writer.writerow([conv_id, language, len(turns), name, f'{result.total:.4f}',
                                          f'{by["user"]:.4f}', f'{by["assistant"]:.4f}', f'{result.user_share:.4f}',
                                          counts['user'], counts['assistant']])
                stats = summary[language, name]
                stats['count'] += 1
                stats['total'] += result.total
                stats['user_ig'] += by['user']
                for turn in result.turns:
                    prefix = '' if args.no_text else turns[turn.index]['content'][:80].replace('\n', ' ').replace('\r', ' ')
                    weight = sum(turn.weights) / turn.n_chunks if turn.n_chunks else 0.0
                    turn_writer.writerow([conv_id, language, name, turn.index, turn.role, turn.n_chunks,
                                          turn.n_active_chunks, f'{weight:.4f}', f'{turn.ig:.4f}',
                                          f'{turn.cumulative_ig:.4f}', prefix])
                    if turn.role == 'user':
                        canonical.append({'conversation_id':conv_id,'source':row.get('source','fixture' if args.toy else 'wildchat'),
                            'language':language,'msg_index':turn.index,
                            'user_turn_no':sum(t['role']=='user' for t in turns[:turn.index+1]),
                            'config':name,'sem_bits':turn.ig / np.log(2),
                            'n_chunks':turn.n_chunks,'n_active_chunks':turn.n_active_chunks,
                            'mean_weight':weight,'ig_nats':turn.ig,'cumulative_ig_nats':turn.cumulative_ig})
                    if turn.role == 'user' and turn.n_chunks:
                        stats['user_chunks'] += 1
                        stats['silenced'] += turn.n_active_chunks == 0
            for vec in embedder.cache.values():
                norm = float(np.linalg.norm(vec))
                norm_count += 1
                norm_sum += norm
                norm_min = norm if norm_min is None else min(norm_min, norm)
                norm_max = norm if norm_max is None else max(norm_max, norm)
            embedder.cache.clear()
    norms = {'count': norm_count, 'min': norm_min, 'mean': norm_sum / norm_count if norm_count else None, 'max': norm_max}
    if norm_count:
        print(f'Embedding norms: min={norm_min:.3f} mean={norms["mean"]:.3f} max={norm_max:.3f}')
    else:
        print('Embedding norms: no evidence embedded')
    print('Summary by language and config (no pooled average):')
    for language in languages:
        for name, config in CONFIGS.items():
            stats = summary[language, name]
            if not stats['count']:
                print(f'{language} | {name}: no dialogues scored')
                continue
            line = (f'{language} | {name}: mean total={stats["total"] / stats["count"]:.4f} '
                    f'mean user_ig={stats["user_ig"] / stats["count"]:.4f}')
            if config.user_relevance != 'none':
                line += (f' silenced user share={stats["silenced"] / stats["user_chunks"]:.4f}'
                         if stats['user_chunks'] else ' silenced user share=n/a')
            print(line)
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    write_turns(run_dir,canonical)
    manifest = {'parameters':vars(args),'status':'completed','axes':['gaussian'],'wall_seconds':time.monotonic()-started,'input_path': str(input_path.resolve()), 'input_sha256': sha256_file(input_path),
                'languages_used': languages, 'n_per_language': args.n_per_language, 'seed': args.seed,
                'filters': {'languages': args.languages, 'top_languages': args.top_languages,
                            'min_turns': args.min_turns, 'max_turns': args.max_turns},
                'model_name': 'HashingEmbedder' if args.toy else args.model,
                'max_seq_length': args.max_seq_length, 'embed_batch_size':args.embed_batch_size, 'model_snapshot_commit': snapshot_commit,
                'configs': {name: asdict(config) for name, config in CONFIGS.items()},
                'versions': {name: version(name) for name in ['numpy', 'sentence_transformers', 'torch', 'promptwork']},
                'promptwork_git_commit': commit, 'embedding_norms': norms,
                'no_text': args.no_text, 'toy': args.toy,
                'utc_timestamp': datetime.now(timezone.utc).isoformat()}
    (run_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote run artifacts to {run_dir}')

