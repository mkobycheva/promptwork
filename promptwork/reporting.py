"""Write numeric axis tables, manifests and summaries; never load a model.

Usage: python -m promptwork summarize RUN_DIRECTORY
HTML reports contain private dialogue text and must remain local; stdout is text-free.
"""
import argparse
import csv
import json
import math
from pathlib import Path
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


def report_data(folder):
    """Join scores to original message indices; missing scores stay unavailable."""
    from .loaders.reader import read_jsonl
    manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    groups={}
    path=folder/'turns.csv'
    if path.exists():
        with path.open(newline='',encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                key=(row['conversation_id'],row.get('config','default'))
                group=groups.setdefault(key,{'id':key[0],'config':key[1],'rows':[],
                    'language':row.get('language',''),'source':row.get('source','')})
                row['msg_index']=int(row['msg_index'])
                row['user_turn_no']=int(row['user_turn_no'])
                for column in SCORE_COLUMNS:
                    value=float(row[column]) if row.get(column) not in (None,'') else None
                    if value is not None and not math.isfinite(value):
                        raise ValueError('Report requires finite numeric scores')
                    row[column]=value
                if any(r['msg_index']==row['msg_index'] for r in group['rows']):
                    raise ValueError('Duplicate message/config score row')
                group['rows'].append(row)
    wanted={key[0] for key in groups}
    records={}
    selected=folder/'selected_dialogues.jsonl'
    if selected.exists():
        records={c['id']:c for c in read_jsonl(selected) if c['id'] in wanted}
    info=manifest.get('input',{})
    original=info.get('path') or manifest.get('input_path')
    expected=info.get('sha256') or manifest.get('input_sha256')
    notices=[]
    # Earlier selected-dialogue exports omitted meta. Recover it only from the
    # checksum-verified original, never from ids or a different file version.
    if original and expected:
        original=Path(original)
        if original.is_file() and sha256_file(original)==expected:
            for record in read_jsonl(original):
                if record['id'] not in wanted:continue
                saved=records.get(record['id'])
                if saved and saved['turns']!=record['turns']:
                    raise ValueError('Report input messages differ from the selected snapshot')
                records[record['id']]=record
        else:
            notices.append('Original input unavailable or changed; only saved selected-dialogue text/metadata is used.')
    for group in groups.values():
        group['rows'].sort(key=lambda r:r['msg_index'])
        record=records.get(group['id'])
        if record:
            for row in group['rows']:
                i=row['msg_index']
                if i<0 or i>=len(record['turns']) or record['turns'][i]['role']!='user':
                    raise ValueError('Score index does not match a user message')
                if sum(m['role']=='user' for m in record['turns'][:i+1])!=row['user_turn_no']:
                    raise ValueError('User turn numbering differs from the saved dialogue')
            group['messages']=record['turns']
            group['meta']=record.get('meta',{})
            group['contributions']={str(i):m['labels']['contribution']
                for i,m in enumerate(record['turns']) if m['role']=='user'
                and 'contribution' in m.get('labels',{})}
        else:
            group['messages']=[]
            group['meta']={}
        group['totals']={}
        for column in SCORE_COLUMNS:
            values=[r[column] for r in group['rows'] if r[column] is not None]
            users=sum(m['role']=='user' for m in group['messages']) if record else len(group['rows'])
            expected_count=users if column=='information_gain_bits' else max(0,users-1)
            group['totals'][column]={'sum':math.fsum(values) if values else None,
                                     'n':len(values),'expected':expected_count}
    return {'status':manifest.get('status','unknown'),'axes':manifest.get('axes',manifest.get('parameters',{}).get('axes',[])),
            'wall_seconds':manifest.get('wall_seconds'),
            'preflight':manifest.get('preflight'),'models':manifest.get('models',{}),
            'parameters':manifest.get('parameters',{}),'versions':manifest.get('versions',{}),
            'token_policy':manifest.get('token_policy',{}),'ig_config':manifest.get('ig_config',{}),
            'error_type':manifest.get('error',{}).get('type') or manifest.get('error_type'),
            'notices':notices,'dialogues':list(groups.values())}


def summarize(root, annotations=None):
    """Write one self-contained, offline HTML review; preserve historical Markdown."""
    from importlib.resources import files
    root=Path(root)
    if not root.is_dir():raise ValueError('Run directory not found')
    runs=[]
    for manifest in sorted(root.rglob('run_manifest.json')):
        run=report_data(manifest.parent)
        run['name']=str(manifest.parent.relative_to(root))
        runs.append(run)
    if not runs:raise ValueError('No run manifests found')
    if annotations is not None:
        saved=json.loads(Path(annotations).read_text(encoding='utf-8'))
        if saved.get('version')!=1 or saved.get('task')!='user_contribution' or not isinstance(saved.get('records'),list):
            raise ValueError('Unsupported annotation format')
        labels={}
        for entry in saved['records']:
            cid=entry.get('conversation_id');index=entry.get('msg_index');value=entry.get('contribution')
            if not isinstance(cid,str) or not cid or type(index) is not int or index<0 or type(value) is not bool:
                raise ValueError('Invalid contribution annotation')
            key=(cid,index)
            if key in labels:raise ValueError('Duplicate contribution annotation')
            labels[key]=entry
        matched=set()
        for run in runs:
            for group in run['dialogues']:
                group['contributions']={}
                for (cid,index),entry in labels.items():
                    if cid!=group['id']:continue
                    messages=group['messages']
                    if index>=len(messages) or messages[index]['role']!='user':
                        raise ValueError('Annotation index does not match a saved user message')
                    user_no=sum(m['role']=='user' for m in messages[:index+1])
                    if entry.get('user_turn_no')!=user_no:
                        raise ValueError('Annotation user turn numbering differs')
                    group['contributions'][str(index)]=entry['contribution']
                    matched.add((cid,index))
        if labels and not matched:raise ValueError('No annotations match this report')
        print(f'Contribution annotations matched: {len(matched)}; outside report: {len(labels)-len(matched)}.')
    payload=json.dumps({'runs':runs,'columns':SCORE_COLUMNS},ensure_ascii=False,allow_nan=False)
    payload=payload.replace('&',r'\u0026').replace('<',r'\u003c').replace('>',r'\u003e')
    template=files('promptwork').joinpath('report_template.html').read_text(encoding='utf-8')
    (root/'report.html').write_text(template.replace('__REPORT_DATA__',payload),encoding='utf-8')
    print('Local HTML report written. It contains dialogue text; keep it private.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Summarize existing run directories; no models.')
    parser.add_argument('run_dir')
    parser.add_argument('--annotations',help='Binary user-contribution annotation JSON')
    args = parser.parse_args(argv)
    summarize(args.run_dir,args.annotations)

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
