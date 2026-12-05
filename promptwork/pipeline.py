"""Select conversations once and score information gain and two influence directions."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
from . import HashingEmbedder, IGConfig, score_dialogue
from . import forward, hindsight
from .embedders import AuditedEmbedder
from .loaders import read_jsonl, load_fixtures
from .loaders.selection import select_dialogues
from .models import cached_snapshot, load_language_model, load_embedder, device_name
from .token_scoring import HFBackend, FakeBackend, preflight
from .reporting import (sha256_file, write_json, source_provenance, versions, Tee,
    write_turns, resume_completed, TURN_COLUMNS, SCORE_COLUMNS)
from .plotting import plot, plot_three_axes

NATS_TO_BITS = 1 / np.log(2)


def parse_args(argv=None, axes=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config')
    ap.add_argument('--real', action='store_true')
    ap.add_argument('--toy', action='store_true')
    ap.add_argument('--input','--jsonl',dest='jsonl')
    ap.add_argument('--language','--languages',dest='language')
    ap.add_argument('--limit','--n-per-language',dest='limit',type=int,default=200)
    ap.add_argument('--min-turns',type=int,default=4)
    ap.add_argument('--max-turns',type=int,default=20)
    ap.add_argument('--select',choices=('all','top','random'),default='random')
    ap.add_argument('--screen-top',type=int,default=20)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--embed-batch-size',type=int,default=32)
    ap.add_argument('--embed-model',default='Qwen/Qwen3-Embedding-0.6B')
    ap.add_argument('--embed-revision',default='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
    ap.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--model-revision',default='7ae557604adf67be50417f59c2c2f167def9a775')
    ap.add_argument('--device',choices=('auto','cpu','cuda','mps'),default='auto')
    ap.add_argument('--dtype',choices=('float32','float16','bfloat16'),default='float32')
    ap.add_argument('--max-seq-length',type=int,default=512)
    ap.add_argument('--k-messages',type=int,default=5)
    ap.add_argument('--max-prompt-tokens',type=int,default=2048)
    ap.add_argument('--max-response-tokens',type=int,default=512)
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--run-dir')
    ap.add_argument('--no-text',action='store_true',help='Score tables and logs are always numeric-only')
    ap.add_argument('--resume',action='store_true')
    initial,_=ap.parse_known_args(argv)
    config=json.loads(Path(initial.config).read_text()) if initial.config else {}
    allowed={a.dest for a in ap._actions}|{'input_sha256','ig_config'}
    if set(config)-allowed:
        ap.error(f'Unknown config keys: {sorted(set(config)-allowed)}')
    ap.set_defaults(**{'input_sha256':None,'ig_config':{},**config})
    args=ap.parse_args(argv)
    args.axes=list(axes or ('information-gain','forward'))
    if args.toy: args.real=False
    if args.select=='top' and 'information-gain' not in args.axes:
        ap.error('--select top requires information-gain')
    if min(args.limit,args.screen_top,args.embed_batch_size,args.max_seq_length,
           args.k_messages,args.max_prompt_tokens,args.max_response_tokens)<1:
        ap.error('Counts and token limits must be positive')
    if not 0<=args.min_turns<=args.max_turns:
        ap.error('Require 0 <= min-turns <= max-turns')
    if args.jsonl:
        args.jsonl=str(Path(args.jsonl).resolve())
        if not args.language or args.language.casefold()=='all' or ',' in args.language:
            ap.error('JSONL runs need one explicit --language')
    return args


def real_models(args):
    """One local-only language model and optional embedder, shared across axes."""
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    device=device_name(args.device)
    embedder=None
    info={}
    if 'information-gain' in args.axes:
        path=cached_snapshot(args.embed_model,args.embed_revision)
        embedder=load_embedder(path,device=device,batch_size=args.embed_batch_size,
                              max_seq_length=args.max_seq_length)
        info['embedder']={'snapshot_path':path,'batch_size':args.embed_batch_size}
    path=cached_snapshot(args.model,args.model_revision)
    model,tokenizer=load_language_model(path,device=device,dtype=args.dtype,seed=args.seed)
    backend=HFBackend.from_loaded_model(model,tokenizer)
    import torch
    info['language_model']={'snapshot_path':path,'dtype':args.dtype,'device':device,
        'gpu_name':torch.cuda.get_device_name() if device=='cuda' else None}
    return embedder,backend,info


def run_experiment(args,out_dir,manifest):
    config=IGConfig(**args.ig_config)
    if args.jsonl:
        checksum=sha256_file(args.jsonl)
        if args.input_sha256 and checksum!=args.input_sha256:
            raise ValueError('Input SHA-256 differs from the pinned config')
        prep_path=Path(args.jsonl).with_suffix('.manifest.json')
        prep=json.loads(prep_path.read_text()) if prep_path.exists() else None
        if prep and prep.get('output_sha256')!=checksum:
            raise ValueError('Input SHA-256 differs from its preparation manifest')
        manifest['input']={'path':args.jsonl,'sha256':checksum,'preparation_manifest':prep}
        selected,languages=select_dialogues(args.jsonl,args.language,args.limit,1,args.seed,
                                            args.min_turns,args.max_turns)
        conversations=list(selected)
        scanned=eligible=0
        for c in read_jsonl(args.jsonl):
            scanned+=1
            eligible+=c['language'].casefold()==args.language.strip().casefold() and args.min_turns<=len(c['turns'])<=args.max_turns
    else:
        conversations=[{**c,'source':c.get('source','fixture')} for c in load_fixtures()]
        languages=sorted({c['language'] for c in conversations})
        scanned=eligible=len(conversations)
    print(f'Conversations: eligible={eligible} loaded={scanned} selected={len(conversations)} (no candidate filter)')
    if not conversations: raise ValueError('No conversations selected')
    manifest['selection']={'counts':{'scanned':scanned,'eligible':eligible,'selected':len(conversations)},
        'languages':languages,'rule':('language/message filters -> sorted hash -> Random(seed:language).sample'
                                    if args.jsonl else 'all packaged fixtures; selection flags ignored')}
    manifest['ig_config']=asdict(config)
    (out_dir/'selected_hashes.txt').write_text(''.join(f"{c['id']}\t{c['language']}\n" for c in conversations))
    with (out_dir/'selected_dialogues.jsonl').open('w',encoding='utf-8') as target:
        for c in conversations:
            target.write(json.dumps({'conversation_hash':c['id'],'language':c['language'],
                                     'turns':c['turns']},ensure_ascii=False)+'\n')
    if args.real:
        base,backend,manifest['models']=real_models(args)
    else:
        base,backend=HashingEmbedder(),FakeBackend()
        manifest['models']={'toy':True}
        print('TOY-ONLY: deterministic fake embeddings and token log-probabilities.')
    embedder=AuditedEmbedder(base,args.max_seq_length) if base is not None and 'information-gain' in args.axes else None
    if args.preflight or args.real and args.dtype=='float32':
        manifest['preflight']=preflight(backend,1)
        if not manifest['preflight']['passed']: raise RuntimeError('Token scorer preflight did not pass')
    gains={}
    for c in conversations:
        gains[c['id']]={t.index:t.information_gain_nats*NATS_TO_BITS for t in
            score_dialogue(c['turns'],embedder,config).turns if t.role=='user'} if embedder else {}
    if not args.jsonl or args.select=='all':
        chosen=conversations
    elif args.select=='top':
        def priority(c):
            users=[i for i,m in enumerate(c['turns']) if m['role']=='user'][1:]
            return sum(gains[c['id']].get(i,0.) for i in users)
        chosen=sorted(conversations,key=lambda c:(-priority(c),c['id']))[:args.screen_top]
    else:
        chosen=random.Random(args.seed).sample(conversations,min(args.screen_top,len(conversations)))
    manifest['judged_hashes']=[c['id'] for c in chosen]
    print(f'Scored Gaussian for {len(conversations)} conversations; evaluating model axes for {len(chosen)}.')
    limits={'max_prompt_tokens':args.max_prompt_tokens,'max_response_tokens':args.max_response_tokens,
            'append_eos':True,'batch_size':1}
    measured={}
    for axis,module in (('forward',forward),('hindsight',hindsight)):
        if axis in args.axes:
            items=module.extract_interactions(chosen,args.k_messages)
            measured[axis]={(r['id'],r['msg_index']):r for r in module.score_interactions(items,backend,**limits)}
    judged={c['id'] for c in chosen}
    rows=[]
    for c in conversations:
        user_no=0
        for index,m in enumerate(c['turns']):
            if m['role']!='user':continue
            user_no+=1
            row={'conversation_id':c['id'],'source':c['source'],'language':c['language'],
                 'msg_index':index,'user_turn_no':user_no,'config':'default',
                 'information_gain_bits':gains[c['id']].get(index)}
            for axis in ('forward','hindsight'):
                if axis not in args.axes:continue
                score=measured[axis].get((c['id'],index))
                reason=('not_selected' if c['id'] not in judged else 'initial_user_turn' if user_no==1 else
                        'no_reference' if axis=='forward' and forward.reference_answer(c['turns']) is None else 'invalid_history')
                row[axis+'_bits_per_token']=score['mean_A_bits'] if score else None
                row[axis+'_abs_bits_per_token']=score['mean_abs_A_bits'] if score else None
                row[axis+'_skip_reason']=score['skip_reason'] if score else reason
            rows.append(row)
    write_turns(out_dir,rows)
    frame=pd.DataFrame(rows).reindex(columns=TURN_COLUMNS)
    summary={name:{'mean':float(frame[name].dropna().mean()) if frame[name].notna().any() else None,
                   'median':float(frame[name].dropna().median()) if frame[name].notna().any() else None}
             for name in SCORE_COLUMNS}
    manifest['summary']=summary
    manifest['embedding_norms']=embedder.stats() if embedder else None
    if args.real and embedder is not None and not np.allclose(embedder.norms,1.,atol=1e-5):
        raise ValueError('Embedding vectors are not L2-normalized')
    manifest['completed_hashes']=[c['id'] for c in chosen]
    manifest['token_policy']={'k_messages':args.k_messages,**limits,'skip_oversized':True,
        'history':'fixed last K nonempty messages; drop leading assistants; never trim the pair',
        'hindsight_template':hindsight.HINDSIGHT_TEMPLATE,'forward_probe':forward.FORWARD_PROBE,
        'eos_token':backend.tokenizer.eos_token,
        'model_context_limit':getattr(backend,'max_sequence_tokens',None)}
    print(json.dumps(summary,allow_nan=False))
    if 'information-gain' in args.axes and 'forward' in args.axes:
        plot(frame,out_dir)
        if 'hindsight' in args.axes:plot_three_axes(frame,out_dir)


def main(argv=None,axes=None):
    args=parse_args(argv,axes)
    out_dir=Path(args.run_dir or 'results/combined/'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    if args.resume and resume_completed(out_dir,args,args.jsonl):return 0
    out_dir.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    manifest={'status':'running','parameters':vars(args),'axes':args.axes,'versions':versions(),
              'preflight_requested':args.preflight or args.real and args.dtype=='float32','preflight':None,
              'source':source_provenance(),'utc_timestamp':datetime.now(timezone.utc).isoformat()}
    try:
        with (out_dir/'run.log').open('w') as log:
            with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
                run_experiment(args,out_dir,manifest)
        manifest['status']='completed'
    except Exception as error:
        if manifest['preflight_requested'] and manifest['preflight'] is None:
            manifest['preflight']={'passed':False,'max_abs_difference':None,
                'rtol':1e-4,'atol':1e-4,'error_type':type(error).__name__}
        manifest.update(status='failed',error={'type':type(error).__name__,
            'conversation_id':getattr(error,'conversation_id',None)})
        (out_dir/'error.txt').write_text(type(error).__name__)
        raise
    finally:
        manifest['wall_seconds']=time.monotonic()-started
        write_json(out_dir/'run_manifest.json',manifest)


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

