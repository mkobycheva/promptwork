"""Offline fake-backend tests; no pretrained model is constructed or downloaded."""
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from promptwork.hindsight import extract_interactions, summarize_advantages
from promptwork.hindsight.scorer import (FakeBackend, FakeTokenizer, HINDSIGHT_TEMPLATE,
    prepare, prompt_ids, response_ids, batched_logprobs, preflight, score_interactions)
from promptwork.hindsight import cli
from promptwork.loaders.selection import select_dialogues


def conversation(identifier='c0', contents=None):
    contents = contents or ['u0', 'AZB', 'signal', 'a1', 'u2', 'a2']
    return {'id': identifier, 'source': 'fixture', 'language': 'English',
            'turns': [{'role': 'user' if i % 2 == 0 else 'assistant', 'content': text}
                      for i, text in enumerate(contents)]}


def test_alignment_and_last_assistant_skip():
    rows = extract_interactions([conversation()])
    assert [(r.msg_index, r.user_turn_no) for r in rows] == [(2, 2), (4, 3)]
    assert all(r.id == 'c0' and r.source == 'fixture' and r.language == 'English' for r in rows)
    assert len(rows[0].history) == 1 and len(rows[1].history) == 3


def test_original_empty_users_still_count():
    row = conversation()
    row['turns'].insert(0, {'role': 'user', 'content': '  '})
    pairs = extract_interactions([row])
    assert [(p.msg_index, p.user_turn_no) for p in pairs] == [(3, 3), (5, 4)]
    assert all(m['content'].strip() for p in pairs for m in p.history)


@pytest.mark.parametrize('contents', [['u0', '  ', 'o0', 'a1'], ['', 'a0', 'o0', 'a1']])
def test_empty_response_or_history_skipped(contents):
    assert extract_interactions([conversation(contents=contents)]) == []


def test_k_and_leading_assistants():
    row = conversation(contents=['u0', 'a0', 'u1', 'a1', 'u2', 'a2', 'o2', 'a3'])
    pair = extract_interactions([row], k_messages=4)[-1]
    assert len(pair.history) == 3
    assert [m['role'] for m in pair.history] == ['user', 'assistant', 'user']
    assert pair.history[0] == row['turns'][2]
    assert len(extract_interactions([row], 1)[-1].history) == 1
    with pytest.raises(ValueError):
        extract_interactions([row], 0)


def test_invalid_internal_roles_skipped_not_repaired():
    row = conversation(contents=['u0', 'u1', 'a0', 'o0'])
    row['turns'][1]['role'] = 'user'
    row['turns'][2]['role'] = 'assistant'
    row['turns'][3]['role'] = 'user'
    assert extract_interactions([row]) == []


def test_empty_followup_is_not_silently_removed():
    pair = extract_interactions([conversation(contents=['u0', 'a0', '', 'a1'])])[0]
    assert pair.msg_index == 2


def test_identity_without_hindsight_block():
    backend = FakeBackend()
    pair = extract_interactions([conversation()])[0]
    p, _ = prompt_ids(backend.tokenizer, pair.history, None)
    r, _ = response_ids(backend.tokenizer, pair.response)
    a = backend.token_logprobs(p, r)
    b = backend.token_logprobs(p.copy(), r.copy())
    assert np.array_equal(b - a, np.zeros(len(r)))
    metrics = summarize_advantages(a, b)
    assert metrics['mean_A'] == metrics['mean_abs_A'] == 0


def test_fake_position_sign_and_two_means():
    pair = extract_interactions([conversation()])[:1]
    backend = FakeBackend()
    prepared = prepare(pair[0], backend.tokenizer)
    base = backend.token_logprobs(prepared.base_prompt, prepared.response)
    hind = backend.token_logprobs(prepared.hindsight_prompt, prepared.response)
    assert np.array_equal(hind - base, [0,1,0,0])  # EOS included.
    row = score_interactions(pair, backend)[0]
    assert row['mean_A'] == row['mean_abs_A'] == .25
    for key in ('mean_A', 'mean_abs_A'):
        assert row[key + '_bits'] == pytest.approx(row[key] / math.log(2))
    assert set(row) == {'id','source','language','msg_index','user_turn_no', *cli.METRICS}
    other = summarize_advantages([-2,-2,-2], [-3,-1,-2])
    assert other['mean_A'] == 0 and other['mean_abs_A'] == pytest.approx(2/3)


def test_response_alignment_eos_and_counters():
    backend = FakeBackend()
    pair = extract_interactions([conversation(contents=['u0', 'AZB  \n', 'signal', 'a1'])])[0]
    full = prepare(pair, backend.tokenizer)
    assert full.response == backend.tokenizer('AZB' + backend.tokenizer.eos_token)['input_ids']
    assert full.response[-1] == backend.tokenizer.eos_token_id
    no_eos = prepare(pair, backend.tokenizer, append_eos=False)
    assert no_eos.response == full.response[:-1]
    short = prepare(pair, backend.tokenizer, 12, 2)
    assert short.base_removed > 0 and short.hindsight_removed > short.base_removed
    assert short.response_removed == 2 and len(short.response) == 2


def test_nondeterministic_response_ids_are_rejected():
    class Changing(FakeTokenizer):
        calls = 0
        def __call__(self, text, add_special_tokens=False):
            result = super().__call__(text, add_special_tokens)
            if text.endswith(self.eos_token):
                self.calls += 1
                result['input_ids'][0] += self.calls
            return result
    pair = extract_interactions([conversation()])[0]
    with pytest.raises(AssertionError, match='identical'):
        prepare(pair, Changing())


def test_chat_template_fallback_and_flags():
    class OldTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert not tokenize and add_generation_prompt
            return super().apply_chat_template(messages, tokenize, add_generation_prompt)
    pair = extract_interactions([conversation()])[0]
    assert prepare(pair, OldTokenizer()).response == prepare(pair, FakeTokenizer()).response
    tok = FakeTokenizer()
    full, removed = prompt_ids(tok, pair.history, pair.followup)
    tail, removed_tail = prompt_ids(tok, pair.history, pair.followup, 20)
    assert tail == full[-20:] and removed == 0 and removed_tail == len(full) - 20


def test_batch_equals_single_sort_restores_order():
    backend = FakeBackend()
    interactions = extract_interactions([conversation('a'), conversation('b', ['u0'*20, 'Z', 'o0', 'a1'])])
    rows = score_interactions(interactions, backend, batch_size=4)
    single = score_interactions(interactions, backend, batch_size=1)
    assert rows == single
    assert preflight(backend)['max_abs_difference'] == 0
    class SingleOnly:
        token_logprobs = backend.token_logprobs
    assert all(np.array_equal(a, b) for a,b in zip(
        batched_logprobs(backend, [[3,4,5],[3]], [[7],[7,8]], 2),
        batched_logprobs(SingleOnly(), [[3,4,5],[3]], [[7],[7,8]], 2)))


def input_file(path):
    rows = [conversation(f'c{i:02}') for i in range(12)]
    path.write_text(''.join(json.dumps({'conversation_hash': r['id'], 'language': r['language'],
                                       'source': r['source'], 'turns': r['turns']}) + '\n' for r in rows))
    return path


def test_cli_artifacts_sampler_force_no_text(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, 'HFBackend', lambda **kw: FakeBackend())
    source = input_file(tmp_path/'input.jsonl')
    model = tmp_path/'model';model.mkdir()
    out = tmp_path/'run'
    args = ['--input',str(source),'--model',str(model),'--languages','English',
            '--n-per-language','5','--seed','42','--run-dir',str(out),
            '--preflight']
    assert cli.main(args) == 0
    with (out/'hindsight_interactions.csv').open() as f:
        reader = csv.DictReader(f);rows=list(reader)
        assert reader.fieldnames == cli.FIELDS
    assert len(rows) == 10 and all(int(r['msg_index']) in (2,4) for r in rows)
    assert not any(k in rows[0] for k in ('response','followup','history','token','token_ids'))
    manifest = json.loads((out/'run_manifest.json').read_text())
    for key in ('model_path','model_snapshot','hindsight_template','k_messages','seed',
                'versions','git_commit','wall_seconds','max_prompt_tokens','max_response_tokens',
                'append_eos','input_sha256','selection','status','preflight'):
        assert key in manifest
    assert manifest['status'] == 'completed' and manifest['hindsight_template'] == HINDSIGHT_TEMPLATE
    assert manifest['preflight']['passed']
    chosen, _ = select_dialogues(source,'English',5,5,42,4,20)
    expected = ''.join(f'{r["id"]}\t{r["language"]}\n' for r in chosen)
    assert (out/'selected_hashes.txt').read_text() == expected
    assert not (out/'advantages.npz').exists()
    with pytest.raises(FileExistsError):
        cli.main(args)
    (out/'unrelated.txt').write_text('synthetic')
    assert cli.main(args+['--force','--no-append-eos']) == 0
    assert (out/'unrelated.txt').exists()


def test_no_torch_import_on_package_import():
    code = 'import sys; import promptwork.hindsight; assert "torch" not in sys.modules; assert "transformers" not in sys.modules'
    result = subprocess.run([sys.executable,'-c',code], env={**os.environ,'HF_HUB_OFFLINE':'1'},
                            capture_output=True, timeout=30)
    assert result.returncode == 0


@pytest.mark.parametrize('base,other', [([],[]), ([-2],[-2,-1]), ([-2],[float('nan')]), ([float('inf')],[-1])])
def test_invalid_metric_inputs(base, other):
    with pytest.raises(ValueError):
        summarize_advantages(base, other)


def test_cached_tokenizer_response_alignment():
    # No Hub lookup or model load. Optional test only when local files/dependency exist.
    cache = Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
    if not cache.is_dir() or importlib.util.find_spec('transformers') is None:
        pytest.skip('Pinned local tokenizer or optional transformers dependency unavailable')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(cache),local_files_only=True)
    pair = extract_interactions([conversation()])[0]
    p = prepare(pair,tok)
    expected, _ = response_ids(tok,pair.response)
    assert p.response == expected and p.response[-1] == tok.eos_token_id


def load_summarizer():
    path = Path(__file__).resolve().parents[1] / 'promptwork/reporting.py'
    spec = importlib.util.spec_from_file_location('summarize_sdpo_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('raises', [False,True])
def test_failed_preflight_is_persisted_and_stops_cli(monkeypatch,tmp_path,raises):
    class BadBatch(FakeBackend):
        def batch_token_logprobs(self,prompts,responses):
            if raises:
                raise ValueError('Synthetic backend failure')
            values=super().batch_token_logprobs(prompts,responses)
            return [a + (.5 if len(prompts)>1 else 0) for a in values]
    monkeypatch.setattr(cli,'HFBackend',lambda **kw: BadBatch())
    source=input_file(tmp_path/'input.jsonl');out=tmp_path/'run';model=tmp_path/'model';model.mkdir()
    args=['--input',str(source),'--model',str(model),'--run-dir',str(out),'--preflight']
    with pytest.raises(RuntimeError,match='preflight'):
        cli.main(args)
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert manifest['status']=='failed' and manifest['preflight_requested']
    assert manifest['preflight']['passed'] is False
    assert manifest['preflight']['max_abs_difference']==(None if raises else .5)
    assert not (out/'hindsight_interactions.csv').exists()
    assert manifest['preflight']['rtol']==manifest['preflight']['atol']==1e-4


def test_fake_csv_manifest_and_full_summary_integration(monkeypatch,tmp_path):
    monkeypatch.setattr(cli,'HFBackend',lambda **kw: FakeBackend())
    source=input_file(tmp_path/'input.jsonl');model=tmp_path/'model';model.mkdir()
    out=tmp_path/'main_wildchat'
    cli.main(['--input',str(source),'--model',str(model),'--run-dir',str(out),
              '--languages','English','--n-per-language','5','--seed','42','--preflight'])
    manifest=json.loads((out/'run_manifest.json').read_text())
    with (out/'hindsight_interactions.csv').open() as stream:
        reader=csv.DictReader(stream);rows=list(reader);fields=reader.fieldnames
    assert manifest['csv_schema']=={'version':3,'columns':fields}
    assert manifest['preflight']['passed'] and manifest['preflight']['max_abs_difference']==0
    chosen,_=select_dialogues(source,'English',5,5,42,4,20)
    interactions=extract_interactions(list(chosen))
    backend=FakeBackend()
    for row,item in zip(rows,interactions):
        prepared=prepare(item,backend.tokenizer)
        base=backend.token_logprobs(prepared.base_prompt,prepared.response)
        hind=backend.token_logprobs(prepared.hindsight_prompt,prepared.response)
        assert float(row['mean_A'])==pytest.approx((hind-base).mean())
        assert float(row['mean_abs_A'])==pytest.approx(np.abs(hind-base).mean())
    load_summarizer().summarize(tmp_path)
    text=(tmp_path/'SUMMARY.md').read_text()
    assert 'Preflight: PASSED' in text and 'max abs difference' in text
    assert 'Mean | Median' in text and 'hindsight_bits_per_token' in text and 'hindsight_abs_bits_per_token' in text
    assert all(word not in text for word in ('specificity','bootstrap','AZB','signal','c00'))


def test_summary_displays_failed_preflight(tmp_path):
    out=tmp_path/'main_wildchat';out.mkdir()
    (out/'run_manifest.json').write_text(json.dumps({'status':'failed',
        'preflight':{'passed':False,'max_abs_difference':.5},'wall_seconds':1}))
    load_summarizer().summarize(tmp_path)
    text=(tmp_path/'SUMMARY.md').read_text()
    assert 'Preflight: FAILED' in text and 'one-by-one): 0.5' in text


def test_requested_preflight_records_setup_failure_even_without_interactions(monkeypatch,tmp_path):
    def unavailable(**kw):
        raise ValueError('Synthetic setup failure')
    monkeypatch.setattr(cli,'HFBackend',unavailable)
    source=tmp_path/'empty.jsonl';source.write_text('');model=tmp_path/'model';model.mkdir()
    out=tmp_path/'run'
    with pytest.raises(ValueError):
        cli.main(['--input',str(source),'--model',str(model),'--run-dir',str(out),'--preflight'])
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert manifest['preflight']=={'passed':False,'max_abs_difference':None,
                                  'rtol':1e-4,'atol':1e-4,'error_type':'ValueError'}
    assert manifest['status']=='failed'


def test_unified_cli_rejects_failed_smoke_preflight(monkeypatch,tmp_path):
    from promptwork.__main__ import main
    source=tmp_path/'input.jsonl'
    rows=[{'conversation_hash':'a','language':'English',
           'turns':conversation()['turns']}]
    source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    model=tmp_path/'model';model.mkdir();out=tmp_path/'output'
    monkeypatch.setattr(cli,'HFBackend',lambda **kw: FakeBackend())
    monkeypatch.setattr(cli,'preflight',lambda *args:{'passed':False,'max_abs_difference':.5})
    with pytest.raises(RuntimeError,match='preflight did not pass'):
        main(['score','--axes','hindsight','--input',str(source),'--model',str(model),
              '--run-dir',str(out),'--n-per-language','10','--preflight'])
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert manifest['status']=='failed' and manifest['preflight']['passed'] is False
    assert manifest['preflight']['max_abs_difference']==.5
    assert not (out/'hindsight_interactions.csv').exists()


def test_only_actual_followup_passes_are_scored_and_output_is_deterministic():
    class Counted(FakeBackend):
        calls = 0
        def token_logprobs(self, prompt_ids, response_ids):
            self.calls += 1
            return super().token_logprobs(prompt_ids, response_ids)
    pairs = extract_interactions([conversation()])
    backend = Counted()
    rows = score_interactions(pairs, backend)
    assert backend.calls == 2 * len(pairs)
    assert rows == score_interactions(pairs, backend)
    assert score_interactions([], backend) == []
    import promptwork.hindsight as hs
    assert not hasattr(hs, 'null_partners')
    with pytest.raises(TypeError):
        score_interactions(pairs, backend, null_control=True)


@pytest.mark.parametrize('flag',['--null-control','--dump-advantages','--tau'])
def test_removed_flags_are_rejected_without_creating_run_directory(tmp_path,flag):
    out = tmp_path/'run'
    with pytest.raises(SystemExit):
        cli.main(['--toy','--run-dir',str(out),flag])
    assert not out.exists()


@pytest.mark.parametrize('x,y,expected', [([1,2,3,4],[4,1,3,2],-.4),
                                         ([1,1,2],[1,2,3],math.sqrt(3)/2)])
def test_shared_numpy_spearman_hand_computed(x,y,expected):
    correlation = load_summarizer().rank_correlation
    assert correlation(x,y) == pytest.approx(expected)
    assert correlation([1,1],[1,2]) is None
    assert correlation([1],[2]) is None
    assert correlation([],[]) is None
