"""Invented positive controls; offline local weights only, never generation."""
import argparse
import csv
import json
import math
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np

from .interactions import Interaction
from .scorer import HFBackend, HINDSIGHT_TEMPLATE, prepare, batched_logprobs

REGISTERED_TYPES = ('correction', 'same_topic', 'unrelated', 'thanks')
TYPES = (*REGISTERED_TYPES, 'empty')
TOKEN_FIELDS = ('case_id', 'followup_type', 'token_index', 'is_eos', 'token_string',
                'is_error_token', 'logp_base', 'logp_hind', 'A', 'followup_n_tokens')
METRICS = ('mean_abs_A', 'mean_A_error_tokens', 'mean_A_other_tokens', 'localization')


def load_cases():
    """Load the twelve packaged, entirely invented cases."""
    return json.loads(Path(__file__).with_name('controls.json').read_text(encoding='utf-8'))


def error_mask(tokenizer, case, ids):
    """Require a complete, unambiguous span in the retained response tokens.

    Offsets are requested on precisely the same response string as prepare().
    A token crossing a span boundary is rejected rather than silently mixing
    correct and erroneous characters. EOS and other zero-width special tokens
    are excluded from both groups.
    """
    if case['y'].count(case['error_text']) != 1:
        raise ValueError('error_not_unique')
    text = case['y'].rstrip() + tokenizer.eos_token
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded['offset_mapping'][:len(ids)]
    if encoded['input_ids'][:len(ids)] != ids or len(offsets) != len(ids):
        raise ValueError('offset_ids_mismatch')
    start = case['y'].index(case['error_text'])
    end = start + len(case['error_text'])
    # Leading whitespace is often merged into a word token; permit only that
    # whitespace outside the marked substring, never other lexical content.
    error, other, covered = [], [], set()
    for token, (a, b) in zip(ids, offsets):
        valid = b > a and token != tokenizer.eos_token_id and a < len(case['y'].rstrip())
        overlap = valid and a < end and b > start
        if overlap and (text[a:start].strip() if a < start else ''):
            raise ValueError('span_boundary_crossing')
        if overlap and (text[end:b].strip() if b > end else ''):
            raise ValueError('span_boundary_crossing')
        error.append(bool(overlap))
        other.append(bool(valid and not overlap))
        if overlap:
            covered.update(range(max(a, start), min(b, end)))
    required = {i for i in range(start, end) if not text[i].isspace()}
    if not required.issubset(covered) or not any(error) or not any(other):
        raise ValueError('span_missing_or_truncated')
    return np.array(error), np.array(other)


def score_cases(cases, backend, *, token_rows=None):
    """Reuse standard preparation and finite checks; score five controls per case."""
    rows, skipped, mapping = [], [], []
    for case in cases:
        prepared = []
        try:
            for kind in TYPES:
                interaction = Interaction(case['id'], 'control', 'English', 2, 2,
                    case['messages_x'], case['y'], '' if kind == 'empty' else case['followups'][kind])
                prepared.append(prepare(interaction, backend.tokenizer))
            ids = prepared[0].response
            assert all(p.response == ids for p in prepared)
            error, other = error_mask(backend.tokenizer, case, ids)
        except (ValueError, TypeError, NotImplementedError, KeyError, AttributeError) as exc:
            # Never serialize tokenizer exception text: it may contain tokens.
            skipped.append({'id': case['id'], 'reason': str(exc) if type(exc) is ValueError
                            and str(exc) in ('error_not_unique', 'offset_ids_mismatch',
                            'span_boundary_crossing', 'span_missing_or_truncated') else 'offset_mapping_unavailable'})
            continue
        mapping.append({'id':case['id'], 'n_error_tokens':int(error.sum()),
                        'prompt_truncated':any(p.base_removed or p.hindsight_removed for p in prepared),
                        'response_truncated':bool(prepared[0].response_removed)})
        prompts = [prepared[0].base_prompt] + [p.hindsight_prompt for p in prepared]
        values = batched_logprobs(backend, prompts, [ids] * len(prompts), batch_size=1,
                                 conversation_ids=[case['id']] * len(prompts))
        for kind, value in zip(TYPES, values[1:]):
            advantages = value - values[0]
            err, rest = float(advantages[error].mean()), float(advantages[other].mean())
            # Overall metrics follow the main pipeline and include EOS;
            # the two localization groups above explicitly exclude EOS.
            row = {'case_id':case['id'], 'followup_type':kind, 'n_tokens':len(ids),
                   'mean_A':float(advantages.mean()), 'mean_abs_A':float(np.abs(advantages).mean()),
                   'mean_A_error_tokens':err, 'mean_A_other_tokens':rest, 'localization':err-rest}
            if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                raise ValueError('Non-finite control metrics for case ' + case['id'])
            rows.append(row)
            if token_rows is not None:
                followup = '' if kind == 'empty' else case['followups'][kind].strip()
                length = len(backend.tokenizer(followup, add_special_tokens=False)['input_ids'])
                strings = backend.tokenizer.convert_ids_to_tokens(ids)
                for j, (token, string) in enumerate(zip(ids, strings)):
                    token_rows.append(dict(case_id=case['id'], followup_type=kind,
                        token_index=j, is_eos=token == backend.tokenizer.eos_token_id,
                        token_string=string, is_error_token=bool(error[j]),
                        logp_base=float(values[0][j]), logp_hind=float(value[j]),
                        A=float(advantages[j]), followup_n_tokens=length))
    return rows, skipped, mapping


def summary(rows):
    """Paired sign counts, with a fixed 10-of-12 criterion (not from literature)."""
    lines = ['# Synthetic control summary', '', 'PRE-REGISTERED: original four follow-ups and fixed criterion.', '', 'All CSV metrics are nats; bits = nats / ln(2).', '',
             '| Follow-up | Metric | Mean nats | Median nats | Mean bits | Median bits |',
             '|---|---|---:|---:|---:|---:|']
    for kind in REGISTERED_TYPES:
        selected = [r for r in rows if r['followup_type'] == kind]
        for metric in METRICS:
            values = [r[metric] for r in selected]
            if values:
                mean, median = float(np.mean(values)), float(np.median(values))
                lines.append(f'| {kind} | {metric} | {mean:.9g} | {median:.9g} | {mean/math.log(2):.9g} | {median/math.log(2):.9g} |')
    paired = {}
    for row in rows:
        paired.setdefault(row['case_id'], {})[row['followup_type']] = row
    counts = {}
    lines += ['', '| Comparator | Cases | Correction localization lower | Correction mean_abs_A larger |',
              '|---|---:|---:|---:|']
    for kind in REGISTERED_TYPES[1:]:
        pairs = [p for p in paired.values() if 'correction' in p and kind in p]
        lower = sum(p['correction']['localization'] < p[kind]['localization'] for p in pairs)
        larger = sum(p['correction']['mean_abs_A'] > p[kind]['mean_abs_A'] for p in pairs)
        counts[kind] = lower
        lines.append(f'| {kind} | {len(pairs)} | {lower} | {larger} |')
    passed = len(paired) == 12 and all(counts[k] >= 10 for k in ('unrelated', 'same_topic'))
    lines += ['', 'Criterion (localization >=10/12 against unrelated AND same_topic; all 12 cases scored): '
              + ('MET' if passed else 'NOT MET'), '']
    return '\n'.join(lines)


def write_results(run_dir, backend, *, force=False, metadata=None, cases=None, dump_tokens=False):
    """Write deterministic numeric outputs; refuse existing directories by default."""
    path = Path(run_dir)
    if path.exists() and not force:
        raise FileExistsError('Run directory exists; use --force')
    token_rows = [] if dump_tokens else None
    rows, skipped, mapping = score_cases(load_cases() if cases is None else cases, backend,
                                          token_rows=token_rows)
    path.mkdir(parents=True, exist_ok=True)
    fields = ['case_id', 'followup_type', 'n_tokens', 'mean_A', *METRICS]
    with (path / 'controls.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if dump_tokens:
        with (path / 'controls_tokens.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=TOKEN_FIELDS)
            writer.writeheader()
            writer.writerows(token_rows)
    (path / 'controls_SUMMARY.md').write_text(summary(rows), encoding='utf-8')
    manifest = {'template':HINDSIGHT_TEMPLATE, 'k_messages':5, 'append_eos':True,
                'max_prompt_tokens':2048, 'max_response_tokens':512,
                'criterion':{'minimum':10, 'denominator':12, 'comparators':['unrelated','same_topic']},
                'csv_units':'nats', 'dump_tokens':dump_tokens, 'followup_types':list(TYPES), 'n_cases_scored':len(mapping), 'skipped':skipped,
                'mapping':mapping, **(metadata or {})}
    (path / 'controls_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Cases scored: {len(mapping)}; skipped: {len(skipped)}')
    for item in skipped:
        print(f"Skipped {item['id']}: {item['reason']}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', choices=('cuda','mps','cpu'), default='cpu')
    parser.add_argument('--dtype', choices=('float32','float16','bfloat16'), default='float32')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dump-tokens', action='store_true',
                        help='Write synthetic response token diagnostics (including separate EOS rows)')
    args = parser.parse_args(argv)
    if Path(args.run_dir).exists() and not args.force:
        parser.error('Run directory exists; use --force')
    path = Path(args.model).expanduser().resolve()
    if not path.is_dir():
        parser.error('--model must be a local snapshot directory')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        parser.error('A fast tokenizer with character offsets is required')
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                                               dtype=getattr(torch, args.dtype))
    model.to(device=args.device, dtype=getattr(torch, args.dtype)).eval()
    backend = HFBackend.from_loaded_model(model, tokenizer)
    versions = {'python':platform.python_version()}
    for package in ('numpy','torch','transformers','tokenizers'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    write_results(args.run_dir, backend, force=args.force, dump_tokens=args.dump_tokens, metadata={
        'model_path':str(path), 'snapshot':path.name, 'dtype':args.dtype, 'device':args.device,
        'gpu_name':torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'versions':versions})


if __name__ == '__main__':
    main()
