"""Measure hindsight log-ratios on locally prepared JSONL; no downloads/generation."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
from promptwork.loaders.selection import select_dialogues
from .interactions import extract_interactions
from .scorer import FakeBackend, HFBackend, HINDSIGHT_TEMPLATE, score_interactions, preflight

METRICS = ['n_tokens', 'log_ratio_sum', 'mean_A', 'mean_abs_A', 'sum_pos', 'sum_neg',
           'frac_abs_gt_tau', 'max_abs_A', 'base_nll_mean', 'log_ratio_sum_bits',
           'mean_A_bits', 'mean_abs_A_bits']
FIELDS = ['id', 'source', 'language', 'msg_index', 'user_turn_no', *METRICS,
          'n_truncated', 'prompt_truncated', 'response_truncated']
NULL_FIELDS = ['mean_A_null', 'mean_abs_A_null', 'frac_abs_gt_tau_null', 'specificity']
OWN_OUTPUTS = ['selected_hashes.txt', 'hindsight_interactions.csv', 'run_manifest.json', 'advantages.npz', 'turns.csv']


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _versions():
    result = {'python': sys.version.split()[0]}
    for name in ('numpy', 'torch', 'transformers', 'promptwork'):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def main(argv=None):
    """Public dispatcher entry point. The HFBackend name is replaceable in tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input')
    parser.add_argument('--toy',action='store_true',help='Use packaged fixtures and a deterministic fake backend')
    parser.add_argument('--languages', default='all')
    parser.add_argument('--n-per-language', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', help='Existing local snapshot path only')
    parser.add_argument('--device', choices=('cuda', 'mps', 'cpu'), default=None)
    parser.add_argument('--dtype',choices=('float32','float16','bfloat16'),default='float32')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--k-messages', type=int, default=5)
    parser.add_argument('--tau', type=float, default=.1, help='Absolute token advantage threshold in nats')
    parser.add_argument('--max-prompt-tokens', type=int, default=2048)
    parser.add_argument('--max-response-tokens', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--append-eos', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--null-control', action='store_true')
    parser.add_argument('--dump-advantages', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args(argv)
    if not args.toy and (not args.input or not args.model):
        parser.error('--input and --model are required unless --toy')
    if min(args.n_per_language, args.k_messages, args.max_prompt_tokens,
           args.max_response_tokens, args.batch_size) < 1 or args.tau < 0 or not math.isfinite(args.tau):
        parser.error('Counts/limits must be positive; tau must be finite and nonnegative')
    out = Path(args.run_dir)
    if args.force and args.resume:
        parser.error('--force and --resume are mutually exclusive')
    if args.resume:
        from ..reporting import resume_completed
        if resume_completed(out,args,args.input):
            return 0
    if out.exists() and not args.force:
        raise FileExistsError('Run directory already exists; use --force to replace owned outputs')
    out.mkdir(parents=True, exist_ok=True)
    if args.force:
        for name in OWN_OUTPUTS:
            path = out / name
            if path.exists():
                path.unlink()
    started = time.monotonic()
    model = Path(args.model or '.').expanduser().resolve()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    try:
        git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
            cwd=Path(__file__).resolve().parents[2], stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    manifest = {'parameters':vars(args),'axes':['hindsight'],'status': 'running', 'utc_timestamp': datetime.now(timezone.utc).isoformat(),
                'input_path': str(Path(args.input).resolve()) if args.input else None, 'input_sha256': None,
                'model_path': str(model), 'model_snapshot': model.name if re.fullmatch('[0-9a-f]{40}', model.name) else None,
                'hindsight_template': HINDSIGHT_TEMPLATE, 'k_messages': args.k_messages, 'tau': args.tau,
                'max_prompt_tokens': args.max_prompt_tokens, 'max_response_tokens': args.max_response_tokens,
                'batch_size': args.batch_size, 'dtype':args.dtype, 'append_eos': args.append_eos, 'seed': args.seed,
                'csv_schema': {'version': 2, 'columns': FIELDS + (NULL_FIELDS if args.null_control else []),
                    'null_definitions': {'mean_A_null': 'mean(null_logp - base_logp), nats',
                        'mean_abs_A_null': 'mean(abs(null_logp - base_logp)), nats',
                        'frac_abs_gt_tau_null': 'mean(abs(null_logp - base_logp) > tau), dimensionless',
                        'specificity': 'mean_abs_A - mean_abs_A_null, nats'}},
                'preflight_requested': args.preflight, 'preflight': None,
                'null_control': args.null_control, 'git_commit': git_commit, 'versions': _versions(),
                'selection': {'languages': args.languages, 'n_per_language': args.n_per_language,
                              'top_languages': 5, 'min_turns': 4, 'max_turns': 20},
                'units': 'nats; named _bits columns divide by ln(2)',
                'interpretation': 'off-policy logged-response likelihood change; log_ratio_sum is not a KL',
                'truncation_definition': 'n_truncated = base prompt removed + hindsight prompt removed + response removed once; null prompt truncation counted separately'}
    manifest_path = out / 'run_manifest.json'
    _write_manifest(manifest_path, manifest)
    try:
        if args.toy and not args.input:
            from ..loaders import load_fixtures
            conversations = [{**c,'source':'fixture'} for c in load_fixtures()]
            languages = sorted({c['language'] for c in conversations})
        else:
            manifest['input_sha256'] = _sha256(args.input)
            chosen, languages = select_dialogues(args.input, args.languages, args.n_per_language,
                                                  5, args.seed, 4, 20)
            conversations = list(chosen)
        manifest['languages_used'] = languages
        manifest['n_conversations'] = len(conversations)
        (out / 'selected_hashes.txt').write_text(''.join(
            f'{c["id"]}\t{c["language"]}\n' for c in conversations), encoding='utf-8')
        interactions = extract_interactions(conversations, args.k_messages)
        manifest['n_interactions'] = len(interactions)
        if interactions or args.preflight:
            backend = FakeBackend() if args.toy else HFBackend(model_path=str(model), device=args.device, seed=args.seed, dtype=args.dtype)
            manifest['device'] = getattr(backend, 'device', 'fake')
            manifest['model_dtype'] = str(next(backend.model.parameters()).dtype) if hasattr(backend,'model') else 'fake'
            manifest['tokenizer_chat_template_sha256'] = hashlib.sha256(
                (getattr(backend.tokenizer, 'chat_template', '') or '').encode()).hexdigest()
            manifest['preflight'] = preflight(backend, args.batch_size) if args.preflight else None
            _write_manifest(manifest_path, manifest)
            if args.preflight and not manifest['preflight']['passed']:
                raise RuntimeError('Hindsight preflight did not pass')
            rows, arrays, diagnostics = score_interactions(interactions, backend, tau=args.tau,
                max_prompt_tokens=args.max_prompt_tokens, max_response_tokens=args.max_response_tokens,
                append_eos=args.append_eos, batch_size=args.batch_size,
                null_control=args.null_control, seed=args.seed)
        else:
            rows, arrays = [], []
            diagnostics = {'null_unavailable': 0, 'null_prompt_truncated_interactions': 0}
            manifest['preflight'] = None
            manifest['model_not_loaded'] = 'no eligible interactions'
        fields = FIELDS + (NULL_FIELDS if args.null_control else [])
        with (out / 'hindsight_interactions.csv').open('w', newline='', encoding='utf-8') as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        from ..reporting import write_turns
        write_turns(out, [dict(conversation_id=r['id'],source=r['source'],language=r['language'],
            msg_index=r['msg_index'],user_turn_no=r['user_turn_no'],config='default',
            hs_mean_A_bits=r['mean_A_bits'],hs_mean_abs_A_bits=r['mean_abs_A_bits'],
            hs_mean_abs_A_null_bits=(r['mean_abs_A_null']/np.log(2) if r.get('mean_abs_A_null') is not None else None),
            hs_specificity_bits=(r['specificity']/np.log(2) if r.get('specificity') is not None else None),
            hs_n_tokens=r['n_tokens'],hs_truncated=r['prompt_truncated'] or r['response_truncated']) for r in rows])
        if args.dump_advantages:
            offsets = np.cumsum([0] + [len(a) for a in arrays], dtype=np.int64)
            values = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float64)
            np.savez_compressed(out / 'advantages.npz', advantages=values, offsets=offsets)
        manifest.update(diagnostics)
        manifest['n_truncated_interactions'] = sum(r['prompt_truncated'] or r['response_truncated'] for r in rows)
        manifest['source_counts'] = {source: sum(r['source'] == source for r in rows)
                                     for source in sorted({r['source'] for r in rows})}
        manifest['output_sha256'] = {name: _sha256(out / name) for name in OWN_OUTPUTS
                                     if name != 'run_manifest.json' and (out / name).is_file()}
        manifest['status'] = 'completed'
        print(f'Hindsight: conversations={len(conversations)} interactions={len(rows)}; status=completed')
    except Exception as exc:
        if args.preflight and manifest.get('preflight') is None:
            manifest['preflight'] = {'passed': False, 'max_abs_difference': None,
                                     'rtol': 1e-4, 'atol': 1e-4, 'error_type': type(exc).__name__}
        manifest.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        manifest['wall_seconds'] = time.monotonic() - started
        _write_manifest(manifest_path, manifest)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Library/model exceptions may echo inputs; only the type is safe to print.
        print(f'Hindsight failed: {type(error).__name__}; see run status in manifest.', file=sys.stderr)
        raise SystemExit(1)
