"""Write numeric axis tables, manifests and summaries; never load a model.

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


SCORE_COLUMNS = ['information_gain_bits','forward_bits_per_token','forward_abs_bits_per_token',
                 'hindsight_bits_per_token','hindsight_abs_bits_per_token']
TURN_COLUMNS = ['conversation_id','source','language','msg_index','user_turn_no','config',
                *SCORE_COLUMNS,'forward_skip_reason','hindsight_skip_reason']


def write_turns(run_dir, rows):
    """Common numeric-only user-turn table; axis-specific files remain auditable."""
    rows = list(rows)
    temporary = Path(run_dir) / 'turns.tmp'
    with temporary.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=TURN_COLUMNS)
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
        outcome = manifest.get('preflight')
        if outcome is not None:
            label = 'PASSED' if outcome.get('passed') is True else 'FAILED'
            difference = outcome.get('max_abs_difference')
            value = f'{difference:.8g}' if isinstance(difference, (int, float)) and math.isfinite(difference) else 'unavailable'
            lines += [f'Preflight: {label}; max abs difference (batched vs one-by-one): {value}.', '']
        path = folder/'turns.csv'
        if not path.exists():
            path = folder/'combined_turns.csv'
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
            for key in SCORE_COLUMNS:
                values = [(1. if r[key]=='True' else 0. if r[key]=='False' else float(r[key]))
                          for r in rows if r.get(key) not in (None,'')]
                if values:
                    lines.append(f'| {key} | {len(values)} | {statistics.mean(values):.6f} | {statistics.median(values):.6f} |')
        if manifest.get('error') or manifest.get('error_type'):
            error = manifest.get('error',{})
            lines += ['', 'Failure type: '+str(error.get('type',manifest.get('error_type','unknown')))]
        lines += ['']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Numeric run summary written.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Summarize existing run directories; no models.')
    parser.add_argument('run_dir')
    args = parser.parse_args(argv)
    summarize(args.run_dir)

def read_rows(directory):
    path=Path(directory)/'turns.csv'
    rows={}
    with path.open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream)
        if not {'conversation_id','msg_index','config',*SCORE_COLUMNS} <= set(reader.fieldnames or []):
            raise ValueError('Missing required score columns')
        for row in reader:
            key=(row['conversation_id'],int(row['msg_index']),row['config'])
            if not key[0] or key in rows:raise ValueError('Empty or duplicate key')
            values=tuple(float(row[k]) if row[k] else None for k in SCORE_COLUMNS)
            if any(v is not None and not math.isfinite(v) for v in values):raise ValueError('Non-finite score')
            rows[key]=values
    return rows


def compare(old,new,tolerance=1e-4):
    result={'old_rows':len(old),'new_rows':len(new),'missing_keys':len(old.keys()-new.keys()),
            'extra_keys':len(new.keys()-old.keys())}
    for i,column in enumerate(SCORE_COLUMNS):
        errors=[abs(old[k][i]-new[k][i]) for k in old.keys()&new.keys()
                if old[k][i] is not None and new[k][i] is not None]
        missing=sum((old[k][i] is None)!=(new[k][i] is None) for k in old.keys()&new.keys())
        result[column+'_mismatches']=missing+sum(e>tolerance for e in errors)
        result['max_abs_'+column]=max(errors,default=0.)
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
    equal = not any(result[k] for k in ('missing_keys','extra_keys',*(c+'_mismatches' for c in SCORE_COLUMNS)))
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
