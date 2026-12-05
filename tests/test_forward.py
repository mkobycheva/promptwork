"""User-turn UIG remains unchanged when ancillary forward outputs are removed."""
import numpy as np
import pandas as pd
import pytest
from promptwork import forward as M


def test_uig_matches_reference_probability_ratio():
    assert M.uig([.2,.5,.3], [.6,.3,.1], 0) == pytest.approx(np.log2(3))


def test_analyze_returns_only_turn_and_uig_with_no_initial_task_score():
    messages = [{'role':role, 'content':text} for role,text in
                [('user','apple'),('assistant','pear'),('user','apple pear'),
                 ('assistant','pear'),('user','pear')]]
    candidates = [M.Candidate('apple'), M.Candidate('pear')]
    forward = M.KeywordForwardScorer()
    frame = M.analyze(messages, candidates, 1, forward)
    assert list(frame) == ['turn', 'forward_bits']
    assert frame['turn'].tolist() == [1,2,3]
    assert pd.isna(frame.iloc[0]['forward_bits'])
    for row, index in zip(frame.iloc[1:].itertuples(), [2,4]):
        before = forward.distribution(messages[:index], candidates)
        after = forward.distribution(messages[:index + 1], candidates)
        assert row.forward_bits == pytest.approx(np.log2(after[1]/before[1]), abs=1e-12)
    empty = M.analyze([], candidates, 1, forward)
    assert empty.empty and list(empty) == ['turn', 'forward_bits']


def test_only_prefixes_adjacent_to_followups_are_scored():
    class Recording(M.KeywordForwardScorer):
        def __init__(self):
            super().__init__()
            self.lengths = []

        def scores(self, messages, candidates):
            self.lengths.append(len(messages))
            return super().scores(messages, candidates)

    forward = Recording()
    messages = [{'role':role, 'content':'invented'}
                for role in ['user','assistant','user','assistant','user','assistant']]
    M.analyze(messages, [M.Candidate('a'),M.Candidate('b')], 0, forward)
    assert forward.lengths == [2,3,4,5]


def test_removed_forward_diagnostics_are_not_public():
    for name in ('entropy','kl','js','igt','outcome','delta_acc','token_waste_ratio',
                 'indel_similarity','label_user_turn','INFO_BITS','REPEAT_TWR'):
        assert not hasattr(M, name)
