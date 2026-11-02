"""Offline exploratory diagnostics for invented controls_tokens.csv only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = ('correction', 'same_topic', 'unrelated', 'thanks', 'empty')
BUCKETS = ('0', '1', '2', '3-5', '6-10', '11+')


def spearman(x, y):
    """Average tied NumPy ranks; undefined for fewer than two or constant values."""
    def ranks(values):
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind='stable')
        result = np.empty(len(values), dtype=float)
        i = 0
        while i < len(values):
            j = i + 1
            while j < len(values) and values[order[j]] == values[order[i]]:
                j += 1
            result[order[i:j]] = (i + j - 1) / 2
            i = j
        return result
    x, y = ranks(x), ranks(y)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def read_tokens(path):
    """Validate keys and align empty-control advantages by case and response index."""
    frame = pd.read_csv(path, keep_default_na=False)
    required = {'case_id','followup_type','token_index','is_eos','token_string',
                'is_error_token','logp_base','logp_hind','A','followup_n_tokens'}
    if not required.issubset(frame.columns):
        raise ValueError('Missing token CSV columns: ' + ', '.join(sorted(required-set(frame.columns))))
    for column in ('is_eos', 'is_error_token'):
        values = frame[column].astype(str).str.lower()
        if not values.isin(['true','false']).all():
            raise ValueError('Invalid boolean column: ' + column)
        frame[column] = values.eq('true')
    keys = ['case_id','followup_type','token_index']
    if frame.duplicated(keys).any():
        raise ValueError('Duplicate token keys')
    for column in ('A','logp_base','logp_hind','token_index','followup_n_tokens'):
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        if not np.isfinite(frame[column]).all():
            raise ValueError('Non-finite column: ' + column)
    if not frame['followup_type'].isin(TYPES).all():
        raise ValueError('Unknown follow-up type')
    if not np.allclose(frame['A'], frame['logp_hind']-frame['logp_base'], rtol=1e-10, atol=1e-10):
        raise ValueError('Advantages disagree with log probabilities')
    complete = [case for case, group in frame.groupby('case_id', sort=True)
                if set(group['followup_type']) == set(TYPES)]
    skipped = sorted(set(frame['case_id']) - set(complete))
    frame = frame[frame['case_id'].isin(complete)].copy()
    empty = frame[frame['followup_type'].eq('empty')][
        ['case_id','token_index','A','token_string','is_eos','is_error_token']]
    empty = empty.rename(columns={'A':'A_empty','token_string':'empty_string',
                                 'is_eos':'empty_eos','is_error_token':'empty_error'})
    frame = frame.merge(empty, on=['case_id','token_index'], how='left', validate='many_to_one')
    if (frame['A_empty'].isna().any()
            or not frame['token_string'].eq(frame['empty_string']).all()
            or not frame['is_eos'].eq(frame['empty_eos']).all()
            or not frame['is_error_token'].eq(frame['empty_error']).all()):
        raise ValueError('Response token alignment with empty control failed')
    # Equal token sets are needed in both directions, not just for left merge.
    for _, group in frame.groupby('case_id'):
        sets = [set(g['token_index']) for _, g in group.groupby('followup_type')]
        if any(s != sets[0] for s in sets):
            raise ValueError('Response token sets differ')
    frame['A_net'] = frame['A'] - frame['A_empty']
    return frame, skipped


def bucket_means(frame):
    """EOS excluded; first average within each case, then give cases equal weight."""
    frame = frame[~frame['is_eos']].copy()
    frame['bucket'] = frame['token_index'].map(lambda j:
        str(int(j)) if j <= 2 else '3-5' if j <= 5 else '6-10' if j <= 10 else '11+')
    within = frame.groupby(['case_id','followup_type','bucket'], sort=True)['A'].mean()
    return within.groupby(['followup_type','bucket']).agg(['mean','count'])


def localizations(frame, k, column='A'):
    """Exclude EOS and original response indices < k; require both token groups."""
    retained = frame[(~frame['is_eos']) & frame['token_index'].ge(k)]
    values = retained.groupby(['case_id','followup_type','is_error_token'])[column].mean().unstack()
    if True not in values.columns or False not in values.columns:
        return pd.Series(dtype=float, name='localization')
    return (values[True]-values[False]).dropna().rename('localization')


def sign_counts(values):
    """Strict paired comparisons, reporting the available denominator for every type."""
    if values.empty:
        return {kind:(0,0) for kind in TYPES[1:]}
    paired = values.unstack('followup_type')
    result = {}
    for kind in TYPES[1:]:
        if 'correction' not in paired or kind not in paired:
            result[kind] = (0,0)
            continue
        pair = paired[['correction',kind]].dropna()
        result[kind] = (int(pair['correction'].lt(pair[kind]).sum()),len(pair))
    return result


def fmt(value):
    return 'NA' if value is None or not np.isfinite(value) else f'{value:.9g}'


def analyze(path):
    """Write one exploratory report next to the token dump; never change its criterion."""
    path = Path(path)
    frame, skipped = read_tokens(path)
    manifest = path.with_name('controls_manifest.json')
    if manifest.exists():
        skipped = sorted(set(skipped) | {entry['id'] for entry in json.loads(
            manifest.read_text(encoding='utf-8')).get('skipped',[])})
    count = frame['case_id'].nunique()
    status = f'Cases used: {count}; skipped cases ({len(skipped)}): ' + (', '.join(skipped) or 'none')
    lines = ['# EXPLORATORY — synthetic control diagnostics', '', status, '',
             'Not pre-registered. All advantages/localizations below are nats. EOS is excluded',
             'from buckets and localization; overall mean_abs_A includes EOS as in controls.csv.',
             'Missing token groups after dropping a prefix are excluded, with denominators shown.', '',
             '## Position buckets (equal case weights)', '',
             '| Type | Position bucket | Cases | Mean A |', '|---|---|---:|---:|']
    buckets = bucket_means(frame)
    for kind in TYPES:
        for bucket in BUCKETS:
            if (kind,bucket) in buckets.index:
                row = buckets.loc[(kind,bucket)]
                lines.append(f'| {kind} | {bucket} | {int(row["count"])} | {fmt(row["mean"])} |')
    for column, title in (('A','Raw'),('A_net','NET (A_type - A_empty)')):
        lines += ['', f'## {title} localization', '',
                  '| Drop k | Type | Cases | Mean | Median |', '|---:|---|---:|---:|---:|']
        comparisons = []
        for k in (0,1,2,3,5):
            values = localizations(frame,k,column)
            for kind in TYPES:
                subset = values[values.index.get_level_values('followup_type') == kind] if not values.empty else values
                lines.append(f'| {k} | {kind} | {len(subset)} | {fmt(subset.mean())} | {fmt(subset.median())} |')
            for kind, (wins,n) in sign_counts(values).items():
                comparisons.append(f'| {k} | {kind} | {wins} | {n} |')
        lines += ['', '| Drop k | Comparator | Correction localization lower | Paired cases |',
                  '|---:|---|---:|---:|', *comparisons]
    overall = frame.groupby(['case_id','followup_type']).agg(
        followup_n_tokens=('followup_n_tokens','first'),mean_abs_A=('A',lambda v:np.abs(v).mean()))
    other = frame[(~frame['is_eos']) & (~frame['is_error_token'])].groupby(
        ['case_id','followup_type'])['A'].mean().rename('other_mean_A')
    joined = overall.join(other)
    lines += ['', '## Follow-up length correlations', '',
              '| Outcome | Rows | Spearman |','|---|---:|---:|']
    for metric in ('mean_abs_A','other_mean_A'):
        pairs = joined[['followup_n_tokens',metric]].dropna()
        rho = spearman(pairs['followup_n_tokens'],pairs[metric])
        lines.append(f'| {metric} | {len(pairs)} | {fmt(rho)} |')
    lines += ['', '## Correction error tokens only', '',
              '| Case | Response index | Token string | A | A_empty |', '|---|---:|---|---:|---:|']
    error = frame[frame['followup_type'].eq('correction') & frame['is_error_token'] & ~frame['is_eos']]
    for row in error.sort_values(['case_id','token_index']).itertuples():
        string = json.dumps(row.token_string,ensure_ascii=True).replace('|','&#124;')
        lines.append(f'| {row.case_id} | {row.token_index} | {string} | {fmt(row.A)} | {fmt(row.A_empty)} |')
    output = path.with_name('controls_exploratory.md')
    output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(status)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Synthetic controls_tokens.csv')
    args = parser.parse_args(argv)
    analyze(args.input)


if __name__ == '__main__':
    main()
