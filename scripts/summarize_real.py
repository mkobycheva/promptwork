"""Summarize local experiment artifacts without copying any conversation text.

Usage: python scripts/summarize_real.py results/real_runs/TIMESTAMP
The record/check subcommands are used by run_real.sh for timing and resumption.
Log diagnostics report only categories/classes and counts, never log messages.
"""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

NAMES = ('wildchat_gaussian', 'wildfeedback_gaussian', 'wildchat_combined', 'wildfeedback_combined')


def digest(path):
    value = hashlib.sha256()
    with open(path, 'rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def record(root, name, stage, args):
    path = root / f'{name}.run.json'
    if stage == 'start':
        device, source, *command = args
        write(path, {'name': name, 'status': 'running', 'device': device,
                     'input_path': str(Path(source).resolve()), 'input_sha256': digest(source),
                     'command': command, 'started_utc': datetime.now(timezone.utc).isoformat(),
                     'started_epoch': time.time()})
    elif stage == 'finish':
        data = load(path)
        code = int(args[0])
        data.update(status='completed' if code == 0 else 'failed', exit_code=code,
                    wall_seconds=time.time() - data['started_epoch'],
                    finished_utc=datetime.now(timezone.utc).isoformat())
        write(path, data)
    else:
        raise ValueError('stage must be start or finish')


def complete(root, name):
    record = load(root / f'{name}.run.json')
    output = root / name
    try:
        manifest = load(output / 'run_manifest.json')
        expected = ('wildchat_scores.csv', 'wildchat_turns.csv') if name.endswith('gaussian') else ('combined_turns.csv', 'screened_turns.csv')
        return (record.get('status') == 'completed' and record.get('exit_code') == 0
                and all((output / f).is_file() for f in expected)
                and bool(manifest) and manifest.get('status', 'completed') == 'completed'
                and digest(record['input_path']) == record['input_sha256'])
    except (OSError, ValueError, KeyError):
        return False


def diagnostics(paths):
    """Only whitelist category names, never return arbitrary exception messages."""
    counts = Counter()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding='utf-8', errors='replace') as src:
            for line in src:
                lower = line.lower()
                if 'warn' in lower:
                    counts['warning lines'] += 1
                if 'unauthenticated' in lower:
                    counts['Hub authentication notices'] += 1
                if 'traceback (most recent call last)' in lower:
                    counts['tracebacks'] += 1
                if 'error' in lower or 'exception' in lower:
                    counts['error/exception lines'] += 1
                if 'out of memory' in lower:
                    counts['out-of-memory notices'] += 1
    return counts


def csv_stats(path):
    count, conversations = 0, set()
    stats = defaultdict(lambda: {'count': 0, 'total': 0., 'user_ig': 0.})
    with path.open(newline='', encoding='utf-8') as src:
        for row in csv.DictReader(src):
            count += 1
            conversations.add(row.get('conversation_id', row.get('conversation')))
            if path.name == 'wildchat_scores.csv':
                key = (row['language'], row['config'])
                value = stats[key]
                value['count'] += 1
                value['total'] += float(row['total'])
                value['user_ig'] += float(row['user_ig'])
    return count, len(conversations), stats


def silenced_shares(path):
    """Aggregate only numeric/role fields, never turn text or source labels."""
    counts = defaultdict(lambda: [0, 0])
    if path.exists():
        with path.open(newline='', encoding='utf-8') as src:
            for row in csv.DictReader(src):
                if row['role'] == 'user' and int(row['n_chunks']) > 0:
                    counts[row['language'], row['config']][0] += 1
                    counts[row['language'], row['config']][1] += int(row['n_active_chunks']) == 0
    return {key: silenced / total for key, (total, silenced) in counts.items()}


def summarize(root):
    lines = ['# Real-run summary', '',
             'No conversation text or candidate text is included. Gaussian means below',
             'are computed from the rounded CSV values (nats). Logs retain exact stdout.', '']
    for name in NAMES:
        data = load(root / f'{name}.run.json')
        output = root / name
        manifest = load(output / 'run_manifest.json')
        lines += [f'## {name}', '']
        silenced = silenced_shares(output / 'wildchat_turns.csv')
        status = data.get('status', 'not started')
        wall = data.get('wall_seconds')
        lines += [f'- Status: {status}; exit: {data.get("exit_code", "unknown")}.',
                  f'- Device: {data.get("device", "unknown")}; wall time: {wall:.2f} s.' if wall is not None else
                  f'- Device: {data.get("device", "unknown")}; wall time: incomplete/not recorded.']
        for filename in ('wildchat_scores.csv', 'wildchat_turns.csv', 'combined_turns.csv', 'screened_turns.csv'):
            path = output / filename
            if not path.exists():
                continue
            count, convs, stats = csv_stats(path)
            lines.append(f'- {filename}: {count} rows; {convs} conversations.')
            # Values printed only for the known English config grid; no input strings copied.
            for (language, config), values in sorted(stats.items()):
                if language != 'English' or not re.fullmatch(r'(both|user_only|assistant_only)\|(none|first_user|previous_assistant|paper)', config):
                    continue
                extra = f'; silenced user share={silenced[language, config]:.4f}' if config.split('|')[1] in ('first_user', 'previous_assistant') and (language, config) in silenced else ''
                lines.append(f'  - English | {config}: mean total={values["total"]/values["count"]:.4f}; '
                             f'mean user_ig={values["user_ig"]/values["count"]:.4f}; n={values["count"]}{extra}.')
        if name.endswith('combined') and manifest:
            lines += [f'- Selected: {manifest.get("selection", {}).get("count", "unknown")}; '
                      f'judged: {len(manifest.get("judged_hashes", []))}; '
                      f'completed: {len(manifest.get("completed_hashes", []))}.']
            table = output / 'combined_turns.csv'
            if table.exists():
                with table.open(newline='', encoding='utf-8') as src:
                    pairs = [(float(r['sem_bits']), float(r['UIG_bits'])) for r in csv.DictReader(src)]
                if pairs:
                    lines.append(f'- Combined config (see run_manifest.json): mean sem_bits={sum(p[0] for p in pairs)/len(pairs):.4f}; '
                                 f'mean UIG_bits={sum(p[1] for p in pairs)/len(pairs):.4f}; n user turns={len(pairs)}.')
            threshold = manifest.get('thresholds', {}).get('sem_low')
            rho = manifest.get('spearman')
            if isinstance(threshold, (int, float)):
                lines.append(f'- sem_low: {threshold:.6f} bits.')
            if isinstance(rho, (int, float)):
                lines.append(f'- Spearman(sem_bits, UIG_bits): {rho:.6f}.')
        counts = diagnostics([root / f'{name}.stdout.log', root / f'{name}.stderr.log'])
        lines.append('- Warnings/errors: ' + (', '.join(f'{key}={value}' for key,value in sorted(counts.items())) or 'none detected in logs.'))
        if status == 'failed':
            lines.append('- Nonzero exit; inspect local logs. Error messages are intentionally not copied here.')
        if status == 'running':
            lines.append('- Completion was not recorded; may be interrupted. This summary does not check processes.')
        lines.append('')
    model_counts = diagnostics([root / 'model_prepare.stdout.log', root / 'model_prepare.stderr.log'])
    if model_counts:
        lines += ['## Model preparation diagnostics', '', ', '.join(f'{k}={v}' for k,v in sorted(model_counts.items())), '']
    (root / 'SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Summary: {root / "SUMMARY.md"}')


def main():
    args = sys.argv[1:]
    if args and args[0] == 'record':
        _, root, name, stage, *rest = args
        record(Path(root), name, stage, rest)
    elif args and args[0] == 'check':
        raise SystemExit(0 if complete(Path(args[1]), args[2]) else 1)
    elif len(args) == 1:
        summarize(Path(args[0]))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
