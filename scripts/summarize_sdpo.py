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
                    if row['source'] not in ('wildchat', 'wildfeedback', 'fixture'):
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
