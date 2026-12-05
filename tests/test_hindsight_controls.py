"""Invented controls only; never construct a neural model or use the network."""
import json
from pathlib import Path

import numpy as np
import pytest

from promptwork.hindsight.controls import load_cases, error_mask, score_cases, summary, write_results
from promptwork.hindsight.scorer import FakeTokenizer, response_ids


class OffsetTokenizer(FakeTokenizer):
    def convert_ids_to_tokens(self, ids):
        return [self.eos_token if i == self.eos_token_id else chr(i-2) for i in ids]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        encoded = super().__call__(text, add_special_tokens=add_special_tokens)
        if return_offsets_mapping:
            offsets, i = [], 0
            while i < len(text):
                if text.startswith(self.eos_token, i):
                    offsets.append((0, 0))
                    i += len(self.eos_token)
                else:
                    offsets.append((i, i+1))
                    i += 1
            encoded['offset_mapping'] = offsets
        return encoded


class CorrectionBackend:
    def __init__(self):
        self.tokenizer = OffsetTokenizer()

    def token_logprobs(self, prompt_ids, response_ids):
        keyword = self.tokenizer('wrong')['input_ids']
        correction = any(prompt_ids[i:i+len(keyword)] == keyword
                         for i in range(len(prompt_ids)-len(keyword)+1))
        return np.array([-3. if correction and token == ord('Z')+2 else -2.
                         for token in response_ids])


def synthetic_cases():
    return [dict(id=f'case-{i}', messages_x=[dict(role='user',content='Give an answer.')],
        y='The value is Z. Record it clearly.', error_text='Z', followups={
            'correction':'That is wrong; replace it.', 'same_topic':'Explain the record.',
            'unrelated':'Describe a tree.', 'thanks':'Thanks.'}) for i in range(12)]


def test_control_schema():
    cases = load_cases()
    assert len(cases) == len({c['id'] for c in cases}) == 12
    for c in cases:
        assert c['y'].count(c['error_text']) == 1
        assert set(c['followups']) == {'correction','same_topic','unrelated','thanks'}
        assert 1 <= len(c['messages_x']) <= 3
        assert c['messages_x'][0]['role'] == 'user'


def test_expanded_dialogues_have_three_pairs_and_shared_reference():
    from promptwork.loaders.schema import from_disk
    from promptwork.hindsight.interactions import extract_interactions

    cases = load_cases()
    conversations = []
    for case in cases:
        dialogues = case['dialogues']
        assert len(dialogues) == 4
        assert {d['meta']['followup_type'] for d in dialogues} == set(case['followups'])
        assert len({d['turns'][-1]['content'] for d in dialogues}) == 1
        for dialogue in dialogues:
            conversation = from_disk(dialogue)
            conversations.append(conversation)
            turns = conversation['turns']
            assert [t['role'] for t in turns] == ['user', 'assistant'] * 3
            assert all(t['content'].strip() for t in turns)
            assert turns[0] == case['messages_x'][0]
            assert turns[1]['content'] == case['y']
            kind = dialogue['meta']['followup_type']
            assert turns[2]['content'] == case['followups'][kind]
            assert dialogue['meta']['scenario_id'] == case['id']
            interactions = extract_interactions([conversation])
            assert [i.msg_index for i in interactions] == [2, 4]
            assert [i.user_turn_no for i in interactions] == [2, 3]
    assert len(conversations) == 48
    assert len({c['id'] for c in conversations}) == 48


def test_offsets_and_eos_exclusion():
    case = synthetic_cases()[0]
    tok = OffsetTokenizer()
    ids, _ = response_ids(tok, case['y'])
    error, other = error_mask(tok, case, ids)
    assert error.sum() == 1
    assert not error[-1] and not other[-1]
    assert error[case['y'].index('Z')]
    with pytest.raises(ValueError, match='truncated'):
        error_mask(tok, case, ids[:4])


def test_fake_control_direction_counts_and_determinism(tmp_path):
    cases, backend = synthetic_cases(), CorrectionBackend()
    rows, skipped, mapping = score_cases(cases, backend)
    assert not skipped and len(mapping) == 12 and len(rows) == 60
    for row in rows:
        correction = row['followup_type'] == 'correction'
        assert row['mean_A_error_tokens'] == (-1. if correction else 0.)
        assert row['mean_A_other_tokens'] == 0.
        assert row['localization'] == (-1. if correction else 0.)
    report = summary(rows)
    assert 'Criterion' in report and ': MET' in report
    for kind in ('same_topic','unrelated','thanks'):
        assert f'| {kind} | 12 | 12 | 12 |' in report
    a, b = tmp_path/'a', tmp_path/'b'
    write_results(a, backend, cases=cases)
    write_results(b, backend, cases=cases)
    for name in ('controls.csv','controls_SUMMARY.md','controls_manifest.json'):
        assert (a/name).read_bytes() == (b/name).read_bytes()
    with pytest.raises(FileExistsError):
        write_results(a, backend, cases=cases)
    write_results(a, backend, force=True, cases=cases)
    assert json.loads((a/'controls_manifest.json').read_text())['n_cases_scored'] == 12


def test_nonfinite_guard():
    class Invalid(CorrectionBackend):
        def token_logprobs(self, prompt_ids, response_ids):
            return np.full(len(response_ids), np.nan)
    with pytest.raises(ValueError, match='case-0'):
        score_cases(synthetic_cases(), Invalid())


def test_cached_fast_tokenizer_mapping():
    transformers = pytest.importorskip('transformers')
    hub = pytest.importorskip('huggingface_hub')
    try:
        path = hub.snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',
            revision='7ae557604adf67be50417f59c2c2f167def9a775', local_files_only=True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    except (OSError, ValueError):
        pytest.skip('Pinned tokenizer absent from local cache')
    for case in load_cases():
        ids, _ = response_ids(tokenizer, case['y'])
        error, other = error_mask(tokenizer, case, ids)
        assert error.any() and other.any() and not error[-1] and not other[-1]


def test_empty_uses_fixed_block_and_preserves_registered_summary():
    from promptwork.hindsight.scorer import HINDSIGHT_TEMPLATE, prompt_ids
    class Recording(CorrectionBackend):
        def __init__(self):
            super().__init__()
            self.prompts = []
        def token_logprobs(self, prompt_ids, response_ids):
            self.prompts.append(prompt_ids)
            return super().token_logprobs(prompt_ids, response_ids)
    backend = Recording()
    case = synthetic_cases()[0]
    rows, _, _ = score_cases([case], backend)
    expected, _ = prompt_ids(backend.tokenizer, case['messages_x'], '')
    assert expected in backend.prompts
    base, _ = prompt_ids(backend.tokenizer, case['messages_x'])
    assert expected != base
    block = backend.tokenizer(HINDSIGHT_TEMPLATE.format(followup=''))['input_ids']
    assert any(expected[i:i+len(block)] == block for i in range(len(expected)))
    assert rows[-1]['followup_type'] == 'empty' and rows[-1]['mean_A'] == 0.
    assert summary(rows) == summary([r for r in rows if r['followup_type'] != 'empty'])
    assert 'PRE-REGISTERED' in summary(rows)


def test_token_dump_columns_eos_and_lengths(tmp_path):
    import csv
    from promptwork.hindsight.controls import TOKEN_FIELDS, TYPES
    case = synthetic_cases()[0]
    backend = CorrectionBackend()
    rows = write_results(tmp_path/'dump', backend, cases=[case], dump_tokens=True)
    with (tmp_path/'dump'/'controls_tokens.csv').open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(TOKEN_FIELDS)
        tokens = list(reader)
    for kind in TYPES:
        group = [r for r in tokens if r['followup_type'] == kind]
        eos = [r for r in group if r['is_eos'] == 'True']
        assert len(eos) == 1 and eos[0] == group[-1]
        assert eos[0]['is_error_token'] == 'False'
        assert [int(r['token_index']) for r in group[:-1]] == list(range(len(group)-1))
        followup = '' if kind == 'empty' else case['followups'][kind].strip()
        assert {int(r['followup_n_tokens']) for r in group} == {len(backend.tokenizer(followup)['input_ids'])}
        assert all(float(r['A']) == float(r['logp_hind'])-float(r['logp_base']) for r in group)
        expected = next(r for r in rows if r['followup_type'] == kind)
        assert np.mean([abs(float(r['A'])) for r in group]) == expected['mean_abs_A']
    write_results(tmp_path/'plain', backend, cases=[case])
    assert not (tmp_path/'plain'/'controls_tokens.csv').exists()
