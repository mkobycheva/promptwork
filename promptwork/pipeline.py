"""Shared file-scoring orchestration; formulas remain in the axis modules.

Use python -m promptwork score --axes information-gain,forward[,hindsight].
--limit is a random eligible sample size, not a prefix. The final assistant
candidate is a reference proxy, not verified truth. Outputs are numeric axis
scores without automatic labels or category thresholds.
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
from .forward import (Candidate, KeywordForwardScorer, HFForwardScorer,
    checked_analyze, validate_forward, reference_forward_scores, NonFiniteScores,
    candidates_for_messages)
from .loaders.selection import select_for_forward as select_jsonl
from .reporting import (sha256_file, write_json, source_provenance, versions, Tee,
    rank_correlation, hindsight_summary, HINDSIGHT_COLUMNS, write_turns, resume_completed)
from .models import cached_snapshot, load_language_model, load_embedder, device_name
from .embedders import AuditedEmbedder
from .plotting import plot, plot_three_axes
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
def information_gain(conv, embedder, config):
    """Return message index -> user-turn Gaussian IG in bits."""
    res = score_dialogue(conv["messages"], embedder, config)
    return {t.index: t.information_gain_nats * NATS_TO_BITS for t in res.turns if t.role == "user"}


def screen_score(conv, gains):
    """Priority: total user information_gain_bits excluding the first user message."""
    users = [k for k, m in enumerate(conv["messages"]) if m["role"] == "user"][1:]
    return sum(gains.get(k, 0.0) for k in users)


COLUMNS = ["conversation", "language", "turn", "information_gain_bits", "forward_bits"]


def parse_args(argv=None, axes=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="Experiment JSON; CLI flags override it")
    ap.add_argument("--hindsight", action="store_true", help="Measure hindsight on forward-judged conversations only")
    ap.add_argument("--real", action="store_true", help="use cached pinned neural models; no downloads")
    ap.add_argument("--jsonl", "--input", dest="jsonl", help="Prepared local JSONL")
    ap.add_argument("--language", "--languages", dest="language", help="One explicit language for JSONL; case-insensitive")
    ap.add_argument("--limit", "--n-per-language", dest="limit", type=int, default=200, help="Random sample size from ALL eligible language rows")
    ap.add_argument("--min-turns", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--select", choices=("all", "top", "random"), default="random")
    ap.add_argument("--screen-top", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-batch-size", type=int, default=32)
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--embed-revision", default="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--model-revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--length-norm", choices=("sum", "mean"), default="mean")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32", help="Language model precision; embedding model stays float32")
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
    args.axes = list(axes or ('information-gain','forward'))
    if args.hindsight and 'hindsight' not in args.axes:
        args.axes.append('hindsight')
    args.hindsight = 'hindsight' in args.axes
    if args.toy:
        args.real = False
    if args.select == 'top' and 'information-gain' not in args.axes:
        ap.error('--select top requires the Gaussian axis')
    if min(args.embed_batch_size, args.limit, args.screen_top, args.max_seq_length, args.max_context_tokens, args.candidate_max_chars) < 1:
        ap.error("Sample sizes and token/character limits must be positive")
    if not 0 <= args.min_turns <= args.max_turns:
        ap.error("Require 0 <= min-turns <= max-turns")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        ap.error("--temperature must be finite and positive")
    if args.jsonl:
        # Relative experiment paths are consistently relative to the repo root.
        path = Path(args.jsonl)
        args.jsonl = str((path if path.is_absolute() else Path.cwd() / path).resolve())
        if not args.language or args.language.casefold() == "all" or "," in args.language:
            ap.error("JSONL runs need one explicit --language; run other languages separately")
    return args


def run_experiment(args, out_dir, manifest):
    if 'forward' not in args.axes:
        return score_without_forward(args,out_dir,manifest)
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
        base, forward, model_info = real_models(args)
        manifest["models"] = model_info
    else:
        base, forward = (HashingEmbedder() if "information-gain" in args.axes else None), KeywordForwardScorer()
        manifest["models"] = {"embedder": "HashingEmbedder", "forward": "KeywordForwardScorer", "toy": True}
        print("toy mode: HashingEmbedder + KeywordForwardScorer (numbers only show the pipeline runs)")
    embedder = AuditedEmbedder(base, args.max_seq_length) if base is not None else None
    for c in convs:
        c["gains"] = (information_gain(c, embedder, config) if "information-gain" in args.axes else
                    {i: float("nan") for i,m in enumerate(c["messages"]) if m["role"] == "user"})
        c["priority"] = screen_score(c, c["gains"])
    if not args.jsonl or args.select == "all":
        chosen = convs
    elif args.select == "top":
        chosen = sorted(convs, key=lambda c: (-c["priority"], c["id"]))[:args.screen_top]
    else:
        chosen = random.Random(args.seed).sample(convs, min(args.screen_top, len(convs)))
    judged = {c["id"] for c in chosen}
    manifest["judged_hashes"] = [c["id"] for c in chosen]
    screened = [{"conversation": c["id"], "language": c["language"], "turn": turn,
                 "information_gain_bits": c["gains"][k], "judged": c["id"] in judged}
                for c in convs
                for turn, k in enumerate((i for i, m in enumerate(c["messages"]) if m["role"] == "user"), 1)]
    pd.DataFrame(screened).to_csv(out_dir / "screened_turns.csv", index=False)
    manifest["embedding_norms"] = embedder.stats() if embedder is not None else None
    if args.real and embedder is not None and not np.allclose(embedder.norms, 1.0, atol=1e-5):
        raise ValueError("Embedding vectors are not L2-normalized")
    write_json(out_dir / "run_manifest.json", manifest)
    print(f"screened {len(convs)} conversations, judging {len(chosen)}")
    rows = []
    for index, c in enumerate(chosen, 1):
        print(f'judging {index}/{len(chosen)}: {c["id"]}', flush=True)
        df = checked_analyze(c["messages"], c["candidates"], c["z"], forward, c["id"])
        user_idx = [k for k, m in enumerate(c["messages"]) if m["role"] == "user"]
        df["information_gain_bits"] = [c["gains"][k] for k in user_idx]
        df.insert(0, "conversation", c["id"])
        df.insert(1, "language", c["language"])
        rows.append(df[COLUMNS])
        manifest["completed_hashes"] = [entry["id"] for entry in chosen[:index]]
        write_json(out_dir / "run_manifest.json", manifest)
    df = pd.concat(rows, ignore_index=True)
    if args.hindsight:
        values, hs_info = hindsight_for_judged(chosen, forward, args.real)
        for j, name in enumerate(HINDSIGHT_COLUMNS):
            df[name] = [values.get((str(row.conversation),int(row.turn)),[None]*len(HINDSIGHT_COLUMNS))[j]
                        for row in df.itertuples()]
        hs_info['summary'] = hindsight_summary(df)
        models = manifest['models']
        hs_info['runtime'] = {'dtype':args.dtype if args.real else 'fake',
            'device':models.get('forward',{}).get('device') if args.real else 'cpu',
            'gpu_name':models.get('cuda_device'), 'torch':manifest['versions']['torch'],
            'transformers':manifest['versions']['transformers'],
            'model_path':models.get('forward',{}).get('snapshot_path') if args.real else None,
            'embedding_model_path':(models.get('embedder') or {}).get('snapshot_path') if args.real else None}
        manifest['hindsight'] = hs_info
        write_json(out_dir / 'run_manifest.json', manifest)
        print('Hindsight summary: ' + json.dumps(hs_info['summary'],allow_nan=False))
        print('Hindsight runtime: ' + json.dumps(hs_info['runtime'],allow_nan=False))
    with pd.option_context("display.width", 220, "display.max_colwidth", 50,
                           "display.float_format", "{:.2f}".format):
        print(df.to_string(index=False))
    rho = rank_correlation(df['information_gain_bits'], df['forward_bits'])
    print(f"Spearman(information_gain_bits, forward_bits) = {rho}")
    manifest["spearman"] = rho
    if "information-gain" in args.axes:
        plot(df, out_dir)
        if args.hindsight:
            plot_three_axes(df, out_dir)
    df.to_csv(out_dir / "combined_turns.csv", index=False)
    by_id = {c['id']: c for c in chosen}
    canonical = []
    for row in df.to_dict(orient='records'):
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
    embed_path = cached_snapshot(args.embed_model, args.embed_revision) if "information-gain" in getattr(args, "axes", ("information-gain","forward")) else None
    forward_path = cached_snapshot(args.model, args.model_revision)
    embedder = (load_embedder(embed_path, device=device,
        batch_size=getattr(args, 'embed_batch_size', 32), max_seq_length=args.max_seq_length)
        if embed_path is not None else None)
    model, tokenizer = load_language_model(forward_path, device=device, dtype=args.dtype, seed=args.seed)
    forward = HFForwardScorer.from_loaded_model(model, tokenizer, length_norm=args.length_norm,
                                            max_context_tokens=args.max_context_tokens)
    forward.temperature = args.temperature
    if args.dtype == 'float32':
        preflight = validate_forward(forward)
    else:
        print('ForwardScorer preflight skipped for non-float32 weights.')
        preflight = {'skipped': True, 'reason': 'non-float32 weights'}
    return embedder, forward, {
        'embedder': {'repo': args.embed_model, 'revision': args.embed_revision, 'snapshot_path': embed_path,
                     'dtype': str(next(embedder.model.parameters()).dtype), 'device': str(embedder.model.device),
                     'batch_size': getattr(args, 'embed_batch_size', 32),
                     'normalize_embeddings': True, 'max_seq_length': args.max_seq_length,
                     'prompt_name': None} if embedder is not None else None,
        'forward': {'repo': args.model, 'revision': args.model_revision, 'snapshot_path': forward_path,
                     'dtype': str(next(forward.model.parameters()).dtype), 'device': device,
                     'length_norm': args.length_norm, 'temperature': args.temperature,
                     'max_context_tokens': args.max_context_tokens, 'probe': forward.probe,
                     'tokenizer_class': type(forward.tok).__name__,
                     'chat_template_sha256': hashlib.sha256((forward.tok.chat_template or '').encode()).hexdigest()},
        'forward_preflight': preflight,
        'cuda_device': torch.cuda.get_device_name() if device == 'cuda' else None,
    }


def hindsight_for_judged(conversations, forward, real):
    from promptwork.hindsight import extract_interactions, score_interactions, FakeBackend, HFBackend
    from promptwork.hindsight.scorer import HINDSIGHT_TEMPLATE
    histories = [{'id':c['id'],'source':c.get('source','fixture'),
                  'language':c['language'],'turns':c['messages']} for c in conversations]
    interactions = extract_interactions(histories, k_messages=5)
    backend = HFBackend.from_loaded_model(forward.model, forward.tok) if real else FakeBackend()
    scored = score_interactions(interactions, backend, batch_size=1)
    values = {(row['id'], row['user_turn_no']): [row['mean_A_bits'], row['mean_abs_A_bits']]
              for row in scored}
    return values, {'k_messages':5,'append_eos':True,'max_response_tokens':512,
                    'max_prompt_tokens':2048,'batch_size':1,
                    'hindsight_template':HINDSIGHT_TEMPLATE,
                    'eos_token':backend.tokenizer.eos_token}



def score_without_forward(args, out_dir, manifest):
    """Gaussian + hindsight without candidate construction or forward judgments."""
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
        path = cached_snapshot(args.model,args.model_revision)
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
                'config':'default','information_gain_bits':turn.information_gain_nats*NATS_TO_BITS})
    # Both axes score the selected set; no separate candidate-based screening.
    interactions = extract_interactions(conversations,5)
    rows = score_interactions(interactions,backend,batch_size=1)
    lookup={(r['id'],r['user_turn_no']):r for r in rows}
    for row in canonical:
        hs=lookup.get((row['conversation_id'],row['user_turn_no']))
        if hs:
            row.update(hindsight_bits_per_token=hs['mean_A_bits'],hindsight_abs_bits_per_token=hs['mean_abs_A_bits'])
    write_turns(out_dir,canonical)
    manifest['embedding_norms'] = embedder.stats()
    print(f'Scored {len(conversations)} conversations; {len(canonical)} user turns; {len(rows)} hindsight interactions.')

from collections import defaultdict
from .loaders.selection import select_dialogues as select_conversations

CONFIGS = {f'{state}|{relevance}':IGConfig(state_roles=state,user_relevance=relevance)
           for state in ('both','user_only') for relevance in ('none','first_user','previous_assistant')}
CONFIGS['assistant_only|paper'] = IGConfig(state_roles='assistant_only',keep_short_turns=False)
class CachingEmbedder:
    def __init__(self, base):
        self.base, self.cache = base, {}

    def embed(self, texts):
        missing = [text for text in dict.fromkeys(texts) if text not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.base.embed(missing)))
        return np.stack([self.cache[text] for text in texts])


def information_gain_main(argv=None):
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
                 'source': 'fixture', 'turns': row['turns']} for row in load_fixtures() if 'candidates' not in row]
        input_path = run_dir / 'toy_input.jsonl'
        input_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    else:
        input_path = Path(args.input)
    selected, languages = select_conversations(input_path, args.languages, args.n_per_language,
                                                args.top_languages, args.seed, args.min_turns, args.max_turns)
    selected = list(selected)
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
        ''.join(f'{row["id"]}\t{row["language"]}\n' for row in selected), encoding='utf-8')
    canonical = []
    summary = defaultdict(list)
    norm_count, norm_sum, norm_min, norm_max = 0, 0.0, None, None
    for row in selected:
        conv_id, language, turns = row['id'], row['language'], row['turns']
        for name, config in CONFIGS.items():
            user_no = 0
            for turn in score_dialogue(turns, embedder, config).turns:
                if turn.role != 'user':
                    continue
                user_no += 1
                bits = turn.information_gain_nats / np.log(2)
                canonical.append({'conversation_id':conv_id,'source':row['source'],
                    'language':language,'msg_index':turn.index,'user_turn_no':user_no,
                    'config':name,'information_gain_bits':bits})
                summary[language, name].append(bits)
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
        for name in CONFIGS:
            values = summary[language, name]
            if values:
                print(f'{language} | {name}: mean information_gain_bits={np.mean(values):.4f} '
                      f'median information_gain_bits={np.median(values):.4f}')
            else:
                print(f'{language} | {name}: no user turns scored')
    write_turns(run_dir,canonical)
    manifest = {'parameters':vars(args),'status':'completed','axes':['information-gain'],'wall_seconds':time.monotonic()-started,'input_path': str(input_path.resolve()), 'input_sha256': sha256_file(input_path),
                'languages_used': languages, 'n_per_language': args.n_per_language, 'seed': args.seed,
                'filters': {'languages': args.languages, 'top_languages': args.top_languages,
                            'min_turns': args.min_turns, 'max_turns': args.max_turns},
                'model_name': 'HashingEmbedder' if args.toy else args.model,
                'max_seq_length': args.max_seq_length, 'embed_batch_size':args.embed_batch_size, 'model_snapshot_commit': snapshot_commit,
                'configs': {name: asdict(config) for name, config in CONFIGS.items()},
                'versions': versions(),
                'source': source_provenance(), 'embedding_norms': norms,
                'no_text': args.no_text, 'toy': args.toy,
                'utc_timestamp': datetime.now(timezone.utc).isoformat()}
    write_json(run_dir / 'run_manifest.json', manifest)
    print(f'Wrote run artifacts to {run_dir}')

