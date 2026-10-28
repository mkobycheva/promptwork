"""Compare two combined_turns.csv files without displaying conversation text.

Usage: python scripts/compare_combined_runs.py OLD_RUN_DIR NEW_RUN_DIR
Keys are (conversation, turn), labels must match exactly, and both numeric
columns use absolute tolerance 1e-4 (no relative tolerance). Exit 0 means equal.
This tool reads CSVs only and never imports or runs a model.
"""
import argparse
import csv
import math
from pathlib import Path


def read_rows(directory):
    path = Path(directory) / 'combined_turns.csv'
    rows = {}
    with path.open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        required = {'conversation', 'turn', 'sem_bits', 'UIG_bits', 'combined_label'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: missing required columns')
        for number, row in enumerate(reader, 2):
            try:
                key = (row['conversation'], int(row['turn']))
                values = (float(row['sem_bits']), float(row['UIG_bits']), row['combined_label'])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'{path}:{number}: invalid key or numeric value') from exc
            if not key[0] or key in rows:
                raise ValueError(f'{path}:{number}: empty or duplicate key')
            if not all(math.isfinite(value) for value in values[:2]):
                raise ValueError(f'{path}:{number}: non-finite score')
            rows[key] = values
    return rows


def compare(old, new, tolerance=1e-4):
    """Return aggregate differences only; never include row text or IDs."""
    common = old.keys() & new.keys()
    result = {'old_rows': len(old), 'new_rows': len(new),
              'missing_keys': len(old.keys() - new.keys()),
              'extra_keys': len(new.keys() - old.keys()), 'label_mismatches': 0,
              'sem_bits_mismatches': 0, 'UIG_bits_mismatches': 0,
              'max_abs_sem_bits': 0., 'max_abs_UIG_bits': 0.}
    for key in common:
        a, b = old[key], new[key]
        result['label_mismatches'] += a[2] != b[2]
        for index, column in enumerate(('sem_bits', 'UIG_bits')):
            error = abs(a[index] - b[index])
            result['max_abs_' + column] = max(result['max_abs_' + column], error)
            result[column + '_mismatches'] += error > tolerance
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old_run')
    parser.add_argument('new_run')
    parser.add_argument('--tolerance', type=float, default=1e-4)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error('tolerance must be finite and nonnegative')
    try:
        result = compare(read_rows(args.old_run), read_rows(args.new_run), args.tolerance)
    except (OSError, ValueError) as exc:
        print(f'FAILED: {exc}')
        return 2
    for name, value in result.items():
        print(f'{name}: {value}')
    equal = not any(result[key] for key in ('missing_keys', 'extra_keys', 'label_mismatches',
                                           'sem_bits_mismatches', 'UIG_bits_mismatches'))
    print('MATCH' if equal else 'DIFFERENT')
    return 0 if equal else 1


if __name__ == '__main__':
    raise SystemExit(main())
