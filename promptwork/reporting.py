"""Write numeric-only per-model/per-source hindsight summaries; never load a model.

Usage: python -m promptwork summarize RUN_DIRECTORY
No text, token strings, conversation IDs or instantiated prompts are copied.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import numpy as np

BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 42

METRICS = ('n_tokens', 'log_ratio_sum', 'mean_A', 'mean_abs_A', 'sum_pos', 'sum_neg',
           'frac_abs_gt_tau', 'max_abs_A', 'base_nll_mean', 'log_ratio_sum_bits',
           'mean_A_bits', 'mean_abs_A_bits', 'mean_A_null', 'mean_abs_A_null',
           'frac_abs_gt_tau_null', 'specificity')


def percentile(values, p):
    ordered = sorted(values)
    at = (len(ordered) - 1) * p
    low, high = math.floor(at), math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def paired_differences(rows):
    """Retain within-interaction pairs; unavailable null values stay missing."""
    result = {}
    for left, right, label in (
            ('mean_A', 'mean_A_null', 'mean_A - mean_A_null'),
            ('frac_abs_gt_tau', 'frac_abs_gt_tau_null', 'frac_abs_gt_tau - frac_abs_gt_tau_null')):
        values = [float(r[left]) - float(r[right]) for r in rows
                  if r.get(left) not in (None, '') and r.get(right) not in (None, '')]
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Non-finite paired metric')
        result[label] = values
    result['specificity'] = [float(r['specificity']) for r in rows
                             if r.get('specificity') not in (None, '')]
    if not all(math.isfinite(v) for v in result['specificity']):
        raise ValueError('Non-finite specificity')
    return result


def specificity_stats(rows):
    values = paired_differences(rows)['specificity']
    return {'n': len(values), 'mean': statistics.mean(values) if values else None,
            'median': statistics.median(values) if values else None,
            'share_positive': sum(v > 0 for v in values) / len(values) if values else None}


def truncation_stats(rows):
    """Separate prompt/response flags; missing null metrics are not imputed."""
    prompt = [str(r['prompt_truncated']).lower() == 'true' for r in rows]
    response = [str(r['response_truncated']).lower() == 'true' for r in rows]
    kept = [row for row, p, r in zip(rows, prompt, response) if not p and not r]
    n = len(rows)
    return {'prompt_share': sum(prompt) / n if n else None,
            'response_share': sum(response) / n if n else None,
            'any_share': sum(p or r for p, r in zip(prompt, response)) / n if n else None,
            'n_non_truncated': len(kept), 'specificity': specificity_stats(kept)}


def cluster_bootstrap(values, conversation_ids, seed=BOOTSTRAP_SEED, positive_share=False):
    """Percentile CI, resampling whole conversations; target is interaction-weighted."""
    values = np.asarray(values, dtype=np.float64)
    ids = np.asarray(conversation_ids, dtype=str)
    if values.ndim != 1 or ids.shape != values.shape or not np.isfinite(values).all():
        raise ValueError('Expected matching finite values and conversation IDs')
    if positive_share:
        values = (values > 0).astype(np.float64)
    _, inverse = np.unique(ids, return_inverse=True)
    n = int(inverse.max()) + 1 if len(inverse) else 0
    result = {'n_conversations': n, 'n_interactions': len(values), 'estimate': None,
              'lower': None, 'upper': None, 'unreliable': n < 30}
    if not n:
        return result
    sums = np.bincount(inverse, weights=values, minlength=n)
    counts = np.bincount(inverse, minlength=n)
    result['estimate'] = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    replicates = np.empty(BOOTSTRAP_REPETITIONS)
    for start in range(0, BOOTSTRAP_REPETITIONS, 200):
        stop = min(start + 200, BOOTSTRAP_REPETITIONS)
        sampled = rng.integers(0, n, size=(stop - start, n))
        replicates[start:stop] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    result['lower'], result['upper'] = map(float, np.quantile(replicates, [.025, .975]))
    return result


def uncertainty_stats(rows):
    spec = [r for r in rows if r.get('specificity') not in (None, '')]
    paired = [r for r in rows if r.get('mean_A') not in (None, '')
              and r.get('mean_A_null') not in (None, '')]
    values = [float(r['specificity']) for r in spec]
    ids = [r['id'] for r in spec]
    return {
        'mean specificity': cluster_bootstrap(values, ids),
        'mean paired difference of mean_A': cluster_bootstrap(
            [float(r['mean_A']) - float(r['mean_A_null']) for r in paired], [r['id'] for r in paired]),
        'share specificity > 0': cluster_bootstrap(values, ids, positive_share=True)}


def average_ranks(values):
    """One-based average ranks for ties, implemented with NumPy only."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Ranks require a finite one-dimensional array')
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def spearman(x, y):
    """Undefined for fewer than two pairs or constant ranks; do not invent zero."""
    x, y = average_ranks(x), average_ranks(y)
    if x.shape != y.shape:
        raise ValueError('Rank correlation requires matching pairs')
    if len(x) < 2:
        return None
    x, y = x - x.mean(), y - y.mean()
    scale = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.clip(np.dot(x, y) / scale, -1., 1.)) if scale else None


def length_correlations(rows):
    result = {}
    for column in ('n_tokens', 'base_nll_mean'):
        paired = [(float(r['specificity']), float(r[column])) for r in rows
                  if r.get('specificity') not in (None, '') and r.get(column) not in (None, '')]
        result[column] = {'n': len(paired), 'rho': spearman(
            [p[0] for p in paired], [p[1] for p in paired])}
    return result


def summarize_hindsight(directory):
    root = Path(directory)
    lines = ['# Hindsight measurement summary', '',
             'Nats unless a column ends in _bits. Logged responses are off-policy;',
             'these log-ratios are not KL estimates, factual novelty or correctness.', '']
    found = False
    for manifest_path in sorted(root.rglob('run_manifest.json')):
        folder = manifest_path.parent
        name = str(folder.relative_to(root))
        if not (folder/'hindsight_interactions.csv').exists() and 'preflight' not in json.loads(manifest_path.read_text()):
            continue
        found = True
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        lines += [f'## {name}', '', f'Status: {manifest.get("status", "unknown")}.']
        outcome = manifest.get('preflight')
        if outcome is None:
            lines.append('Preflight: not run.')
        else:
            label = 'PASSED' if outcome.get('passed') is True else 'FAILED'
            difference = outcome.get('max_abs_difference')
            value = f'{difference:.8g}' if isinstance(difference,(int,float)) and math.isfinite(difference) else 'unavailable'
            lines.append(f'Preflight: {label}; max abs difference (batched vs one-by-one): {value}.')
        wall = manifest.get('wall_seconds')
        if isinstance(wall, (int, float)):
            lines.append(f'Wall time: {wall:.2f} seconds.')
        lines += [f'Selected conversations: {manifest.get("n_conversations", 0)}; '
                  f'interactions: {manifest.get("n_interactions", 0)}.',
                  f'Null control unavailable: {manifest.get("null_unavailable", 0)} interactions.', '']
        groups = defaultdict(list)
        source_ids = defaultdict(set)
        path = folder / 'hindsight_interactions.csv'
        if path.exists():
            with path.open(newline='', encoding='utf-8') as source:
                for row in csv.DictReader(source):
                    if row['source'] not in ('wildchat', 'wildfeedback', 'wildfeedback-curated', 'fixture'):
                        raise ValueError('Unknown source label')
                    groups[row['source']].append(row)
                    source_ids[row['source']].add(row['id'])
        for source, rows in sorted(groups.items()):
            lines += [f'### Source: {source}', '',
                      f'{len(rows)} interactions; {len(source_ids[source])} contributing conversations.', '',
                      '| Metric | Mean | Median | p10 | p90 |', '|---|---:|---:|---:|---:|']
            for key in METRICS:
                values = [float(row[key]) for row in rows if row.get(key) not in (None, '')]
                if not values:
                    continue
                if not all(math.isfinite(v) for v in values):
                    raise ValueError('Non-finite numeric metric')
                lines.append(f'| {key} | {statistics.mean(values):.6f} | {statistics.median(values):.6f} | '
                             f'{percentile(values,.1):.6f} | {percentile(values,.9):.6f} |')
            lines += ['', '| Paired difference | Mean | Median | n |', '|---|---:|---:|---:|']
            for label, values in paired_differences(rows).items():
                if values:
                    lines.append(f'| {label} | {statistics.mean(values):.6f} | '
                                 f'{statistics.median(values):.6f} | {len(values)} |')
            for label, values in [('All', specificity_stats(rows)),
                                  ('Non-truncated', truncation_stats(rows)['specificity'])]:
                if values['n']:
                    lines += ['', f"{label} specificity: mean={values['mean']:.6f}; "
                              f"median={values['median']:.6f}; share > 0={values['share_positive']:.4f}; "
                              f"n={values['n']}."]
                else:
                    lines += ['', f'{label} specificity: unavailable (no eligible paired interactions).']
            lines += ['', f'Conversation-cluster bootstrap: {BOOTSTRAP_REPETITIONS} repetitions; '
                      f'seed={BOOTSTRAP_SEED}; 95% percentile intervals (interaction-weighted).', '',
                      '| Statistic | Estimate | 95% interval | Conversations | Reliability |',
                      '|---|---:|---|---:|---|']
            for label, interval in uncertainty_stats(rows).items():
                n = interval['n_conversations']
                if not n:
                    lines.append(f'| {label} | unavailable | unavailable | 0 | no eligible pairs |')
                else:
                    reliability = 'UNRELIABLE (<30 conversations)' if interval['unreliable'] else '>=30 conversations'
                    lines.append(f"| {label} | {interval['estimate']:.6f} | "
                                 f"[{interval['lower']:.6f}, {interval['upper']:.6f}] | {n} | {reliability} |")
            for column, correlation in length_correlations(rows).items():
                rho = correlation['rho']
                value = f'{rho:.6f}' if rho is not None else 'undefined (too few pairs or constant ranks)'
                lines += ['', f"Spearman(specificity, {column}) = {value}; paired n={correlation['n']}."]
            truncation = truncation_stats(rows)
            lines += ['', f"Prompt-truncated share: {truncation['prompt_share']:.4f}; "
                      f"response-truncated share: {truncation['response_share']:.4f}; "
                      f"any-truncation share: {truncation['any_share']:.4f}.",
                      f"Non-truncated interactions: {truncation['n_non_truncated']}.", '']
    if not found:
        lines.append('No run manifests found; no measurements summarized.')
    (root / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Numeric hindsight summary written.')


import hashlib
import subprocess
import sys
from importlib import metadata
ROOT = Path(__file__).resolve().parents[1]

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Atomic metadata replacement so an interrupted run retains valid JSON."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def source_provenance():
    paths = ['promptwork', 'configs', 'pyproject.toml']
    hashes = {}
    for name in paths:
        path = ROOT / name
        files = [path] if path.is_file() else path.rglob('*')
        for file in files:
            if file.is_file() and file.suffix in ('.py', '.json', '.toml', '.txt') and not any(
                    part in ('__pycache__', 'results', 'results_combined', '.venv', 'data') for part in file.relative_to(ROOT).parts):
                hashes[str(file.relative_to(ROOT))] = sha256_file(file)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {'git_commit': commit, 'git_dirty': dirty, 'source_sha256': dict(sorted(hashes.items()))}


def versions():
    result = {'python': sys.version.split()[0]}
    for name in ('numpy', 'pandas', 'matplotlib', 'torch', 'transformers',
                 'sentence-transformers', 'huggingface_hub', 'promptwork'):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def rank_correlation(x, y):
    """NumPy Spearman with average tied ranks, dropping unavailable pairs."""
    x, y = np.asarray(x,dtype=float), np.asarray(y,dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 2:
        return None
    ranks = []
    for values in (x[good],y[good]):
        _, inverse, counts = np.unique(values,return_inverse=True,return_counts=True)
        ranks.append((np.cumsum(counts) - (counts - 1)/2)[inverse])
    if any(np.ptp(r) == 0 for r in ranks):
        return None
    return float(np.corrcoef(*ranks)[0,1])


def hindsight_summary(df):
    stats = {}
    for name in HS_COLUMNS:
        values = df[name].dropna().astype(float).to_numpy()
        stats[name] = {'mean':float(values.mean()) if len(values) else None,
                       'median':float(np.median(values)) if len(values) else None}
    available = df['hs_mean_abs_A_bits'].notna()
    return {'columns':stats, 'turns_with_hindsight':int(available.sum()),
            'turns_without_hindsight':int((~available).sum()),
            'spearman_with_sem_bits':rank_correlation(df['hs_mean_abs_A_bits'],df['sem_bits']),
            'spearman_with_UIG_bits':rank_correlation(df['hs_mean_abs_A_bits'],df['UIG_bits'])}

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


HS_COLUMNS = ['hs_mean_A_bits','hs_mean_abs_A_bits','hs_mean_abs_A_null_bits',
              'hs_specificity_bits','hs_n_tokens','hs_truncated']

TURN_COLUMNS = ['conversation_id','source','language','msg_index','user_turn_no','config',
                'sem_bits','UIG_bits',*HS_COLUMNS]


def write_turns(run_dir, rows):
    """Common numeric-only user-turn table; axis-specific files remain auditable."""
    rows = list(rows)
    extras = sorted({key for row in rows for key in row if key not in TURN_COLUMNS})
    temporary = Path(run_dir) / 'turns.tmp'
    with temporary.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=TURN_COLUMNS+extras)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(Path(run_dir)/'turns.csv')


def summarize(root):
    """Summarize any run or tree of runs without rendering text-bearing columns."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError('Run directory not found')
    lines = ['# Run summary','','Numeric metrics only; no conversation text.','']
    for manifest_path in sorted(root.rglob('run_manifest.json')):
        folder = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        lines += [f'## {folder.relative_to(root)}','',
                  f"Status: {manifest.get('status','completed')}; wall seconds: {manifest.get('wall_seconds','unavailable')}.",'']
        path = folder/'turns.csv'
        if not path.exists():
            path = folder/'combined_turns.csv'
        if not path.exists():
            path = folder/'wildchat_turns.csv'
        if not path.exists():
            lines += ['No turn table.','']
            continue
        groups = defaultdict(list)
        with path.open(newline='',encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if row.get('role','user') == 'user':
                    groups[row.get('source','unspecified'),row.get('language','unspecified'),row.get('config','default')].append(row)
        for (source,language,config), rows in sorted(groups.items()):
            n = len({r.get('conversation_id',r.get('conversation')) for r in rows})
            lines += [f'{source} / {language} / {config}: {n} conversations; {len(rows)} user turns.','',
                      '| Metric | n | Mean | Median |','|---|---:|---:|---:|']
            for key in ('sem_bits','UIG_bits','ig',*HS_COLUMNS):
                values = [(1. if r[key]=='True' else 0. if r[key]=='False' else float(r[key]))
                          for r in rows if r.get(key) not in (None,'')]
                if values:
                    lines.append(f'| {key} | {len(values)} | {statistics.mean(values):.6f} | {statistics.median(values):.6f} |')
        hs = manifest.get('hindsight',{}).get('summary')
        if hs:
            lines += ['', 'Hindsight coverage: '+str(hs['turns_with_hindsight'])+' with values; '+
                      str(hs['turns_without_hindsight'])+' without values.']
        if manifest.get('error') or manifest.get('error_type'):
            error = manifest.get('error',{})
            lines += ['', 'Failure type: '+str(error.get('type',manifest.get('error_type','unknown')))]
        lines += ['']
    if list(root.rglob('hindsight_interactions.csv')) or any(
            'preflight' in json.loads(p.read_text()) for p in root.rglob('run_manifest.json')):
        summarize_hindsight(root)
        lines += ['', (root/'SUMMARY.md').read_text(encoding='utf-8')]
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Numeric run summary written.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Summarize existing run directories; no models.')
    parser.add_argument('run_dir')
    args = parser.parse_args(argv)
    summarize(args.run_dir)

def read_rows(directory):
    path = Path(directory) / 'combined_turns.csv'
    rows = {}
    with path.open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        required = {'conversation', 'turn', 'sem_bits', 'UIG_bits'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: missing required columns')
        for number, row in enumerate(reader, 2):
            try:
                key = (row['conversation'], int(row['turn']))
                values = tuple(float(row[column]) if row[column] else None
                               for column in ('sem_bits', 'UIG_bits'))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'{path}:{number}: invalid key or numeric value') from exc
            if not key[0] or key in rows:
                raise ValueError(f'{path}:{number}: empty or duplicate key')
            if not all(value is None or math.isfinite(value) for value in values):
                raise ValueError(f'{path}:{number}: non-finite score')
            rows[key] = values
    return rows


def compare(old, new, tolerance=1e-4):
    """Return aggregate differences only; never include row text or IDs."""
    common = old.keys() & new.keys()
    result = {'old_rows': len(old), 'new_rows': len(new),
              'missing_keys': len(old.keys() - new.keys()),
              'extra_keys': len(new.keys() - old.keys()),
              'sem_bits_mismatches': 0, 'UIG_bits_mismatches': 0,
              'max_abs_sem_bits': 0., 'max_abs_UIG_bits': 0.}
    for key in common:
        a, b = old[key], new[key]
        for index, column in enumerate(('sem_bits', 'UIG_bits')):
            if a[index] is None or b[index] is None:
                result[column + '_mismatches'] += a[index] != b[index]
                continue
            error = abs(a[index] - b[index])
            result['max_abs_' + column] = max(result['max_abs_' + column], error)
            result[column + '_mismatches'] += error > tolerance
    return result


def compare_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old_run')
    parser.add_argument('new_run')
    parser.add_argument('--tolerance', type=float, default=1e-4)
    args = parser.parse_args(argv)
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error('tolerance must be finite and nonnegative')
    try:
        result = compare(read_rows(args.old_run), read_rows(args.new_run), args.tolerance)
    except (OSError, ValueError) as exc:
        print(f'FAILED: {exc}')
        return 2
    for name, value in result.items():
        print(f'{name}: {value}')
    equal = not any(result[key] for key in ('missing_keys', 'extra_keys',
                                           'sem_bits_mismatches', 'UIG_bits_mismatches'))
    print('MATCH' if equal else 'DIFFERENT')
    return 0 if equal else 1



def resume_completed(directory,args,input_path=None):
    """Skip a completed matching run; never overwrite an incomplete run."""
    directory = Path(directory)
    if not directory.exists():
        return False
    manifest = json.loads((directory/'run_manifest.json').read_text())
    current = {k:v for k,v in vars(args).items() if k not in ('resume','run_dir','force')}
    recorded = {k:v for k,v in manifest.get('parameters',{}).items() if k not in ('resume','run_dir','force')}
    if manifest.get('status') != 'completed' or current != recorded or not (directory/'turns.csv').is_file():
        raise ValueError('Run is incomplete or parameters differ; use a new directory')
    if input_path and sha256_file(input_path) != manifest.get('input_sha256',manifest.get('input',{}).get('sha256')):
        raise ValueError('Input changed since completed run')
    print('Completed matching run skipped.')
    return True


def run_logged(function,argv):
    """Capture single-axis CLI output and timing without modifying resumed runs."""
    if any(flag in argv for flag in ('--help','-h')):
        return function(argv)
    import io
    import time
    from contextlib import redirect_stdout, redirect_stderr
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--run-dir')
    args,_ = options.parse_known_args(argv)
    if not args.run_dir:
        return function(argv)
    directory = Path(args.run_dir)
    existed = directory.exists()
    buffer = io.StringIO()
    started = time.monotonic()
    completed = False
    try:
        with redirect_stdout(Tee(sys.stdout,buffer)), redirect_stderr(Tee(sys.stderr,buffer)):
            result = function(argv)
        completed = True
        return result
    finally:
        if not existed and directory.is_dir():
            (directory/'run.log').write_text(buffer.getvalue(),encoding='utf-8')
            path = directory/'run_manifest.json'
            manifest = json.loads(path.read_text()) if path.exists() else {}
            manifest.setdefault('status','completed' if completed else 'failed')
            manifest.setdefault('wall_seconds',time.monotonic()-started)
            write_json(path,manifest)
