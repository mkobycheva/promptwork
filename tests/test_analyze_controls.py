"""Hand-computed exploratory diagnostics on invented numeric token tables."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pandas')
SPEC = importlib.util.spec_from_file_location('analyze_controls',
    Path(__file__).resolve().parents[1]/'promptwork'/'control_analysis.py')
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def token_csv(path):
    rows = []
    for case, length, error_A, tail in [('a',15,-4.,2.),('b',12,-8.,6.)]:
        for kind in analysis.TYPES:
            for index in range(length+1):
                eos = index == length
                error = index == 3
                value = error_A if kind == 'correction' and error else 0.
                if kind == 'empty':
                    value = 2. if error else 1.
                if kind == 'thanks' and index >= 11 and not eos:
                    value = tail
                rows.append(dict(case_id=case,followup_type=kind,token_index=index,
                    is_eos=eos,token_string='<eos>' if eos else f't{index}',is_error_token=error,
                    logp_base=-20.,logp_hind=-20.+value,A=value,
                    followup_n_tokens=0 if kind=='empty' else 5))
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_hand_computed_buckets_net_localization_and_signs(tmp_path):
    path = tmp_path/'controls_tokens.csv'
    token_csv(path)
    frame, skipped = analysis.read_tokens(path)
    assert not skipped
    buckets = analysis.bucket_means(frame)
    # Equal case weighting: (2+6)/2=4, rather than pooling four vs one tail tokens.
    assert buckets.loc[('thanks','11+'),'mean'] == 4.
    assert buckets.loc[('correction','3-5'),'mean'] == -2.
    assert buckets.loc[('empty','0'),'mean'] == 1.
    assert np.all(frame[frame.followup_type.eq('empty')].A_net == 0.)
    for k in (0,1,2,3):
        raw = analysis.localizations(frame,k)
        net = analysis.localizations(frame,k,'A_net')
        assert raw.loc[('a','correction')] == -4.
        assert raw.loc[('b','correction')] == -8.
        assert net.loc[('a','correction')] == -5.
        assert net.loc[('b','correction')] == -9.
        assert analysis.sign_counts(raw) == {kind:(2,2) for kind in analysis.TYPES[1:]}
        assert analysis.sign_counts(net) == analysis.sign_counts(raw)
    assert analysis.localizations(frame,5).empty  # no error token remains
    output = analysis.analyze(path)
    report = output.read_text()
    assert 'EXPLORATORY' in report and 'Cases used: 2; skipped cases (0): none' in report
    assert '| thanks | 11+ | 2 | 4 |' in report
    assert '| 0 | correction | 2 | -6 | -6 |' in report
    assert '| 0 | correction | 2 | -7 | -7 |' in report
    assert '| 5 | unrelated | 0 | 0 |' in report
    assert '| mean_abs_A | 10 |' in report
    assert '| a | 3 | "t3" | -4 | 2 |' in report
    before = output.read_bytes()
    assert analysis.analyze(path).read_bytes() == before


def test_spearman_ties_and_constant():
    assert analysis.spearman([1,2,2,4],[4,1,1,0]) == pytest.approx(-1.)
    assert analysis.spearman([1,1],[0,1]) is None


def test_missing_followups_reported_and_alignment_checked(tmp_path):
    path = tmp_path/'controls_tokens.csv'
    token_csv(path)
    import pandas as pd
    data = pd.read_csv(path)
    missing = data[~(data.case_id.eq('b') & data.followup_type.eq('empty'))]
    missing.to_csv(path,index=False)
    frame, skipped = analysis.read_tokens(path)
    assert skipped == ['b'] and set(frame.case_id) == {'a'}
    token_csv(path)
    data = pd.read_csv(path)
    data.loc[data.followup_type.eq('empty') & data.token_index.eq(0),'token_string'] = 'mismatch'
    data.to_csv(path,index=False)
    with pytest.raises(ValueError,match='alignment'):
        analysis.read_tokens(path)
