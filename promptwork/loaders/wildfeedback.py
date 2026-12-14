"""Pinned annotation parquet -> reconstructed, content-addressed conversations.

Only sat_dsat_annotation is read. Labels are raw metadata, never scoring inputs
or selection criteria. Public text stays local. The source JSON is an array.
"""
import os
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import sys
import tempfile
from .wildchat import existing_output, sampled, sha256_file

REPO = 'microsoft/WildFeedback'
SOURCE_REVISION = '8b1a3e530b949d6aacfad6ba8912e209a05bc846'
REVISION = '33d02fbd1fca43c7192de3dbcc6ac67522b7c9bc'
FILE = 'sat_dsat_annotation/train/0000.parquet'
LABEL_COLUMNS = {'state': 'State', 'intent': 'Intent', 'domain': 'Domain',
                 'preceding': 'Preceeding', 'satisfied': 'Satisfaction',
                 'dissatisfied': 'Disatisfaction',
                 'satisfaction_reason': 'Satisfaction-Justificiation',
                 'dissatisfaction_reason': 'Dissatisfaction-Justificiation'}
COLUMNS = ['TurnId', 'UtterranceId', 'Role', 'Content', *LABEL_COLUMNS.values()]


def parquet_rows(paths):
    """Stream bounded batches, including across row groups and file boundaries."""
    import pyarrow.parquet as pq
    for path in paths:
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            for batch in parquet.iter_batches(batch_size=1000, row_groups=[group], columns=COLUMNS):
                yield from batch.to_pylist()


def reconstruct(rows, stats=None):
    """Yield valid conversations; count invalid groups without silently losing them.

    A boundary is UtterranceId == 0. The open group survives input batch/file
    boundaries. Error counts contain structural reasons, never conversation text.
    """
    stats = stats if stats is not None else Counter()
    current = []
    def finish(group):
        stats['conversations_reconstructed'] += 1
        reasons = set()
        if len(group) % 2:
            reasons.add('incomplete_exchange')
        for i, row in enumerate(group):
            if row['UtterranceId'] != i:
                reasons.add('utterance_sequence')
            if row['TurnId'] != i // 2 + 1:
                reasons.add('turn_sequence')
            if row['Role'] != ('User' if i % 2 == 0 else 'Agent'):
                reasons.add('role_sequence')
            if not isinstance(row['Content'], str) or not row['Content'].strip():
                reasons.add('empty_content')
        turns = []
        if not reasons:
            try:
                for row in group:
                    labels = {key: row[column] for key, column in LABEL_COLUMNS.items()}
                    for key in ('satisfaction_reason', 'dissatisfaction_reason'):
                        labels[key] = json.loads(labels[key])
                        if not isinstance(labels[key], list):
                            raise ValueError('reason must decode to list')
                    turns.append({'role': 'user' if row['Role'] == 'User' else 'assistant',
                                  'content': row['Content'], 'labels': labels})
            except (ValueError, TypeError):
                reasons.add('invalid_reason_json')
        if reasons:
            stats['validation_failures'] += 1
            for reason in reasons:
                stats['failure_' + reason] += 1
            return None
        stats['valid_conversations'] += 1
        pairs = [(t['role'], t['content']) for t in turns]
        canonical = json.dumps(pairs, ensure_ascii=False, separators=(',', ':'))
        conv_hash = hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:32]
        domains = Counter(t['labels']['domain'] for t in turns if t['labels']['domain'] is not None)
        return {'conversation_hash': conv_hash, 'language': 'English', 'turns': turns,
                'source': 'wildfeedback', 'meta': {'domain': domains.most_common(1)[0][0] if domains else None}}
    for row in rows:
        stats['rows_scanned'] += 1
        if row['UtterranceId'] == 0 and current:
            result = finish(current)
            if result is not None:
                yield result
            current = []
        current.append(row)
    if current:
        result = finish(current)
        if result is not None:
            yield result


def parameters(min_messages=4, max_messages=20, sample_fraction=.05, sample_salt='promptwork-v1'):
    """Return all output-affecting, pinned preparation parameters."""
    return {'repo': REPO, 'revision': REVISION, 'source_revision': SOURCE_REVISION,
            'subset': 'sat_dsat_annotation', 'min_messages': min_messages,
            'max_messages': max_messages, 'sample_fraction': sample_fraction,
            'sample_salt': sample_salt,
            'id_canonicalization': 'sha256(UTF8 JSON role/content pairs; ensure_ascii=False,separators=comma:colon)[:32]'}


def prepare_files(files, params, out_dir='data/wildfeedback', force=False):
    """Prepare local parquet files once; return output, manifest, skipped."""
    import pyarrow
    import huggingface_hub
    if not 0 < params['sample_fraction'] <= 1 or not 0 <= params['min_messages'] <= params['max_messages']:
        raise ValueError('Require 0 < fraction <= 1 and 0 <= min <= max messages')
    output = Path(out_dir) / f'wildfeedback_English_{params["revision"][:8]}_f{params["sample_fraction"]:g}.jsonl'
    if existing_output(output, params, force):
        return output, json.loads(output.with_suffix('.manifest.json').read_text()), True
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        db = sqlite3.connect(str(Path(temp) / 'sort.sqlite'))
        try:
            db.execute('CREATE TABLE rows (hash TEXT PRIMARY KEY, payload TEXT)')
            for row in reconstruct(parquet_rows([path for _, path, _ in files]), stats):
                if not params['min_messages'] <= len(row['turns']) <= params['max_messages']:
                    stats['message_filter_rejected'] += 1
                    continue
                if not sampled(row['conversation_hash'], params['sample_fraction'], params['sample_salt']):
                    stats['sample_rejected'] += 1
                    continue
                payload = json.dumps(row, ensure_ascii=False)
                inserted = db.execute('INSERT OR IGNORE INTO rows VALUES (?,?)', (row['conversation_hash'], payload)).rowcount
                stats['dialogues_written' if inserted else 'duplicate_content_hashes'] += 1
            db.commit()
            staged = Path(temp) / 'output.jsonl'
            with staged.open('w', encoding='utf-8', newline='\n') as target:
                for (payload,) in db.execute('SELECT payload FROM rows ORDER BY hash'):
                    target.write(payload + '\n')
            manifest = {**params, **dict(stats),
                        'conversations_reconstructed': stats['conversations_reconstructed'],
                        'validation_failures': stats['validation_failures'],
                        'dialogues_written': stats['dialogues_written'],
                        'downloaded_files': [{'name': n, 'size_bytes': size, 'sha256': sha256_file(p)} for n,p,size in files],
                        'output_sha256': sha256_file(staged),
                        'versions': {'python': platform.python_version(), 'pyarrow': pyarrow.__version__,
                                     'huggingface_hub': huggingface_hub.__version__},
                        'utc_timestamp': datetime.now(timezone.utc).isoformat()}
            staged.replace(output)
            output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        finally:
            db.close()
    print(f'Reconstructed {stats["conversations_reconstructed"]} conversations over {stats["rows_scanned"]} rows; '
          f'validation failures={stats["validation_failures"]}; unique dialogues written={stats["dialogues_written"]}')
    for key in sorted(stats):
        if key.startswith('failure_'):
            print(f'{key}: {stats[key]}')
    print(f'Wrote {output}')
    return output, manifest, False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--min-messages', type=int, default=4)
    parser.add_argument('--max-messages', type=int, default=20)
    parser.add_argument('--sample-fraction', type=float, default=.05)
    parser.add_argument('--sample-salt', default='promptwork-v1')
    parser.add_argument('--out-dir', default='data/wildfeedback')
    parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--yes', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    params = parameters(args.min_messages, args.max_messages, args.sample_fraction, args.sample_salt)
    output = Path(args.out_dir) / f'wildfeedback_English_{REVISION[:8]}_f{args.sample_fraction:g}.jsonl'
    if not 0 < args.sample_fraction <= 1 or not 0 <= args.min_messages <= args.max_messages or args.max_workers < 1:
        parser.error('Invalid message bounds, fraction or worker count')
    if existing_output(output, params, args.force):
        return
    from huggingface_hub import HfApi, snapshot_download
    listing = HfApi().list_repo_tree(REPO, repo_type='dataset', revision=REVISION,
                                   path_in_repo='sat_dsat_annotation/train')
    sizes = {f.path: f.size for f in listing if hasattr(f, 'size')}
    size = sizes[FILE]
    print(f'Selected 1 file; download up to {size / 1e9:.3f} GB ({size} bytes)', flush=True)
    if size > 5_000_000_000:
        parser.exit(2, 'Download exceeds 5 GB; obtain explicit approval before proceeding.\n')
    if not args.yes:
        if not sys.stdin.isatty():
            parser.exit(2, 'Non-interactive session: pass --yes to approve download.\n')
        if input('Download annotation parquet? (y/N) ').strip().lower() != 'y':
            return
    snapshot = snapshot_download(REPO, repo_type='dataset', revision=REVISION,
                                 allow_patterns=[FILE], max_workers=args.max_workers)
    prepare_files([(FILE, Path(snapshot)/FILE, size)], params, args.out_dir, args.force)
