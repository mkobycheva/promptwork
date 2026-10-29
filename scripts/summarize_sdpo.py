"""Write numeric-only per-model/per-source hindsight summaries; never load a model.

Usage: python scripts/summarize_sdpo.py results/sdpo/TIMESTAMP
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


def summarize(directory):
    root = Path(directory)
    lines = ['# Hindsight measurement summary', '',
             'Nats unless a column ends in _bits. Logged responses are off-policy;',
             'these log-ratios are not KL estimates, factual novelty or correctness.', '']
    found = False
    for name in ('main_wildchat', 'main_wildfeedback', 'second_wildchat', 'second_wildfeedback'):
        folder = root / name
        manifest_path = folder / 'run_manifest.json'
        if not manifest_path.exists():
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir')
    args = parser.parse_args(argv)
    summarize(args.run_dir)


if __name__ == '__main__':
    main()
