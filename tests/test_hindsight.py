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
from promptwork.hindsight import extract_interactions, null_partners, summarize_advantages
from promptwork.hindsight.scorer import (FakeBackend, FakeTokenizer, HINDSIGHT_TEMPLATE,
    prepare, prompt_ids, response_ids, batched_logprobs, preflight, score_interactions)
from promptwork.hindsight import __main__ as cli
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
    assert metrics['log_ratio_sum'] == metrics['mean_A'] == metrics['mean_abs_A'] == 0


def test_fake_position_sign_and_all_aggregates():
    pair = extract_interactions([conversation()])[:1]
    rows, advantages, _ = score_interactions(pair, FakeBackend(), tau=.1)
    assert np.array_equal(advantages[0], [0, 1, 0, 0])  # Includes EOS; no ignored initial tokens.
    row = rows[0]
    assert row['n_tokens'] == 4 and row['log_ratio_sum'] == 1
    assert row['mean_A'] == row['mean_abs_A'] == .25
    assert row['sum_pos'] == 1 and row['sum_neg'] == 0
    assert row['frac_abs_gt_tau'] == .25 and row['max_abs_A'] == 1
    assert row['base_nll_mean'] == 2
    for key in ('log_ratio_sum', 'mean_A', 'mean_abs_A'):
        assert row[key + '_bits'] == pytest.approx(row[key] / math.log(2))
    other = summarize_advantages([-2, -2, -2], [-3, -1, -2], tau=1)
    assert other['sum_neg'] == -1 and other['sum_pos'] == 1 and other['frac_abs_gt_tau'] == 0


def test_response_alignment_eos_and_counters():
    backend = FakeBackend()
    pair = extract_interactions([conversation(contents=['u0', 'AZB  \n', 'signal', 'a1'])])[0]
    full = prepare(pair, backend.tokenizer)
    assert full.response == backend.tokenizer('AZB' + backend.tokenizer.eos_token)['input_ids']
    assert full.response[-1] == backend.tokenizer.eos_token_id
    no_eos = prepare(pair, backend.tokenizer, append_eos=False)
    assert no_eos.response == full.response[:-1]
    short = prepare(pair, backend.tokenizer, 12, 2)
    rows, _, _ = score_interactions([pair], backend, max_prompt_tokens=12, max_response_tokens=2)
    assert short.base_removed > 0 and short.hindsight_removed > short.base_removed
    assert rows[0]['response_truncated'] and rows[0]['prompt_truncated']
    assert rows[0]['n_truncated'] == short.base_removed + short.hindsight_removed + short.response_removed
    assert short.response_removed == 2 and rows[0]['n_tokens'] == 2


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
    rows, arrays, _ = score_interactions(interactions, backend, batch_size=4, null_control=True)
    single, single_arrays, _ = score_interactions(interactions, backend, batch_size=1, null_control=True)
    assert rows == single
    assert all(np.array_equal(a, b) for a, b in zip(arrays, single_arrays))
    assert preflight(backend)['max_abs_difference'] == 0
    class SingleOnly:
        token_logprobs = backend.token_logprobs
    assert all(np.array_equal(a, b) for a,b in zip(
        batched_logprobs(backend, [[3,4,5],[3]], [[7],[7,8]], 2),
        batched_logprobs(SingleOnly(), [[3,4,5],[3]], [[7],[7,8]], 2)))


def test_null_pairing_priority_determinism_and_unavailable():
    pairs = extract_interactions([conversation('a'), conversation('b'), conversation('c')])
    chosen = null_partners(pairs, 42)
    assert chosen == null_partners(pairs, 42)
    assert all(j != i and pairs[i].id != pairs[j].id for i, j in enumerate(chosen))
    same_conv = pairs[:2]
    assert null_partners(same_conv) == [1, 0]
    assert null_partners(pairs[:1]) == [None]
    rows, _, stats = score_interactions(pairs[:1], FakeBackend(), null_control=True)
    assert rows[0]['mean_abs_A_null'] is None and rows[0]['specificity'] is None
    assert stats['null_unavailable'] == 1


def test_null_specificity():
    pairs = extract_interactions([conversation('a', ['u0','AZB','signal','a1']),
                                  conversation('b', ['u1','AZB','other','a2'])])
    rows, _, _ = score_interactions(pairs, FakeBackend(), null_control=True)
    assert rows[0]['mean_abs_A_null'] == 0 and rows[0]['specificity'] == .25
    assert rows[1]['mean_abs_A'] == 0 and rows[1]['specificity'] == -.25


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
            '--null-control','--dump-advantages','--preflight']
    assert cli.main(args) == 0
    with (out/'hindsight_interactions.csv').open() as f:
        reader = csv.DictReader(f);rows=list(reader)
        assert reader.fieldnames == cli.FIELDS + cli.NULL_FIELDS
    assert len(rows) == 10 and all(int(r['msg_index']) in (2,4) for r in rows)
    assert not any(k in rows[0] for k in ('response','followup','history','token','token_ids'))
    manifest = json.loads((out/'run_manifest.json').read_text())
    for key in ('model_path','model_snapshot','hindsight_template','k_messages','tau','seed',
                'versions','git_commit','wall_seconds','max_prompt_tokens','max_response_tokens',
                'append_eos','input_sha256','selection','status','preflight'):
        assert key in manifest
    assert manifest['status'] == 'completed' and manifest['hindsight_template'] == HINDSIGHT_TEMPLATE
    assert manifest['preflight']['passed']
    chosen, _ = select_dialogues(source,'English',5,5,42,4,20)
    expected = ''.join(f'{r["id"]}\t{r["language"]}\n' for r in chosen)
    assert (out/'selected_hashes.txt').read_text() == expected
    with np.load(out/'advantages.npz', allow_pickle=False) as dump:
        assert all(dump[key].dtype.kind in 'fiu' for key in dump.files)
        assert len(dump['offsets']) == len(rows)+1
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


@pytest.mark.parametrize('base,other,tau', [([],[],.1), ([-2],[-2,-1],.1), ([-2],[float('nan')],.1), ([-2],[-1],-.1)])
def test_invalid_metric_inputs(base, other, tau):
    with pytest.raises(ValueError):
        summarize_advantages(base, other, tau)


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
    path = Path(__file__).resolve().parents[1] / 'scripts/summarize_sdpo.py'
    spec = importlib.util.spec_from_file_location('summarize_sdpo_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_null_metrics_reuse_same_passes():
    class Counted(FakeBackend):
        calls = 0
        def token_logprobs(self, prompt_ids, response_ids):
            self.calls += 1
            return super().token_logprobs(prompt_ids, response_ids)
    pairs = extract_interactions([conversation('a', ['u0','AZB','signal','a1']),
                                  conversation('b', ['u1','AZB','other','a2'])])
    backend = Counted()
    rows, _, _ = score_interactions(pairs, backend, null_control=True)
    assert backend.calls == 6  # Two base, two actual hindsight, two null; no added passes.
    assert rows[0]['mean_A_null'] == 0 and rows[0]['frac_abs_gt_tau_null'] == 0
    assert rows[1]['mean_A_null'] == .25 and rows[1]['frac_abs_gt_tau_null'] == .25
    computed = load_summarizer().paired_differences(rows)
    assert computed['mean_A - mean_A_null'] == [.25, -.25]
    assert computed['frac_abs_gt_tau - frac_abs_gt_tau_null'] == [.25, -.25]
    assert computed['specificity'] == [.25, -.25]
    one, _, _ = score_interactions(pairs[:1], FakeBackend(), null_control=True)
    assert all(one[0][key] is None for key in cli.NULL_FIELDS)


def test_truncation_splits_preserve_missing_nulls():
    module = load_summarizer()
    rows = [{'specificity': s, 'prompt_truncated': p, 'response_truncated': r}
            for s,p,r in [(.25,False,False),(-.25,'False','False'),(2,True,False),(3,False,True)]]
    result = module.truncation_stats(rows)
    assert result['prompt_share'] == result['response_share'] == .25
    assert result['any_share'] == .5 and result['n_non_truncated'] == 2
    assert result['specificity'] == {'n':2,'mean':0,'median':0,'share_positive':.5}
    assert module.specificity_stats(rows)['mean'] == 1.25
    assert module.truncation_stats(rows[2:])['specificity']['n'] == 0
    assert module.truncation_stats([])['prompt_share'] is None
    missing = [{**rows[0], 'specificity':None}]
    assert module.truncation_stats(missing)['specificity']['mean'] is None


def test_cluster_bootstrap_conversation_weights_and_determinism():
    module = load_summarizer()
    values, ids = [0.,0.,0.,4.], ['a','a','a','b']
    first = module.cluster_bootstrap(values, ids, seed=42)
    assert first == module.cluster_bootstrap(values, ids, seed=42)
    assert first['estimate'] == 1  # Interaction mean, not mean of cluster means (=2).
    assert first['lower'] <= 1 <= first['upper']
    assert first['n_conversations'] == 2 and first['unreliable']
    share = module.cluster_bootstrap(values, ids, positive_share=True)
    assert share['estimate'] == .25
    constant = module.cluster_bootstrap([2.5]*40, [str(i) for i in range(40)])
    assert constant['estimate'] == constant['lower'] == constant['upper'] == 2.5
    assert not constant['unreliable']
    assert module.cluster_bootstrap([],[])['n_conversations'] == 0
    with pytest.raises(ValueError):
        module.cluster_bootstrap([float('nan')],['a'])


@pytest.mark.parametrize('x,y,expected', [([1,2,3,4],[4,1,3,2],-.4),
                                         ([1,1,2],[1,2,3],math.sqrt(3)/2)])
def test_numpy_spearman_hand_computed(x,y,expected):
    module = load_summarizer()
    assert module.spearman(x,y) == pytest.approx(expected)
    assert module.spearman([1,1],[1,2]) is None
    assert module.spearman([1],[2]) is None
    assert module.spearman([],[]) is None
    with pytest.raises(ValueError):
        module.spearman([1],[1,2])


def test_length_correlations_use_matching_available_rows():
    rows=[{'specificity':s,'n_tokens':n,'base_nll_mean':b} for s,n,b in
          [(1,10,4),(2,20,3),(3,30,2),(None,40,1)]]
    result=load_summarizer().length_correlations(rows)
    assert result['n_tokens']['rho'] == pytest.approx(1)
    assert result['base_nll_mean']['rho'] == pytest.approx(-1)
    assert result['n_tokens']['n'] == result['base_nll_mean']['n'] == 3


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
              '--languages','English','--n-per-language','5','--seed','42',
              '--null-control','--preflight'])
    manifest=json.loads((out/'run_manifest.json').read_text())
    with (out/'hindsight_interactions.csv').open() as f:
        reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
    assert manifest['csv_schema']['version']==2
    assert manifest['csv_schema']['columns']==fields
    assert set(manifest['csv_schema']['null_definitions'])==set(cli.NULL_FIELDS)
    assert manifest['preflight']['passed'] is True and manifest['preflight']['max_abs_difference']==0
    chosen,_=select_dialogues(source,'English',5,5,42,4,20)
    interactions=extract_interactions(list(chosen));partners=null_partners(interactions,42)
    backend=FakeBackend()
    for row,item,partner in zip(rows,interactions,partners):
        prepared=prepare(item,backend.tokenizer)
        base=backend.token_logprobs(prepared.base_prompt,prepared.response)
        prompt,_=prompt_ids(backend.tokenizer,item.history,interactions[partner].followup)
        a_null=backend.token_logprobs(prompt,prepared.response)-base
        assert float(row['mean_A_null'])==pytest.approx(a_null.mean())
        assert float(row['mean_abs_A_null'])==pytest.approx(np.abs(a_null).mean())
        assert float(row['frac_abs_gt_tau_null'])==pytest.approx((np.abs(a_null)>.1).mean())
    load_summarizer().summarize(tmp_path)
    text=(tmp_path/'SUMMARY.md').read_text()
    for phrase in ['Preflight: PASSED','max abs difference','Paired difference','Mean | Median',
                   '2000 repetitions','seed=42','UNRELIABLE (<30 conversations)',
                   'Prompt-truncated share','response-truncated share','Non-truncated specificity',
                   'Spearman(specificity, n_tokens)','Spearman(specificity, base_nll_mean)']:
        assert phrase in text
    assert 'AZB' not in text and 'signal' not in text and 'c00' not in text
    result=summarize_advantages([-2,-2],[-1,-2],tau=1,null=[-1,-2])
    assert result['mean_A_null']==.5 and result['frac_abs_gt_tau_null']==0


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


def test_smoke_runner_rejects_false_preflight_from_stub_cli(tmp_path):
    # This interpreter stub never imports HF or constructs a model. It deliberately
    # simulates a misbehaving CLI that exits zero despite a failed preflight.
    fake=tmp_path/'fake_python'
    fake.write_text('#!/usr/bin/env python3\n'+r'''
import json,os,subprocess,sys
from pathlib import Path
args=sys.argv[1:];real=os.environ['SDPO_TEST_PYTHON']
if args[0]=='-':
    code=sys.stdin.read()
    if 'snapshot_download' in code:
        Path(args[1]).write_text(json.dumps({'main':{'path':os.environ['SDPO_TEST_MODEL']}}))
        raise SystemExit(0)
    if 'preflight' in code and 'outcome' in code:
        raise SystemExit(subprocess.run([real,*args],input=code,text=True,timeout=10).returncode)
elif args[0]=='-c':
    raise SystemExit(subprocess.run([real,*args],timeout=10).returncode)
elif args[:2]==['-m','promptwork.hindsight']:
    out=Path(args[args.index('--run-dir')+1]);out.mkdir()
    assert args[args.index('--n-per-language')+1]=='10'
    assert '--preflight' in args
    (out/'run_manifest.json').write_text(json.dumps({'status':'completed',
        'preflight':{'passed':False,'max_abs_difference':.5}}))
    raise SystemExit(0)
elif args[0]=='scripts/summarize_sdpo.py':
    raise SystemExit(subprocess.run([real,*args],timeout=10).returncode)
raise SystemExit(99)
''')
    fake.chmod(0o755);source=tmp_path/'input.jsonl';source.write_text('{}\n')
    model=tmp_path/'model';model.mkdir();out=tmp_path/'output'
    env={**os.environ,'PYTHON':str(fake),'SMOKE':'1','SECOND_MODEL':'0','DEVICE':'cpu',
         'WILDCHAT_INPUT':str(source),'WILDFEEDBACK_INPUT':str(source),
         'SDPO_TEST_PYTHON':sys.executable,'SDPO_TEST_MODEL':str(model),'HF_HUB_OFFLINE':'1'}
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run(['bash','scripts/run_sdpo.sh',str(out)],cwd=root,env=env,
                          capture_output=True,text=True,timeout=30)
    assert result.returncode==1
    assert 'SMOKE preflight was not confirmed as passed.' in (out/'main_wildchat.stderr.log').read_text()
    assert not (out/'main_wildfeedback').exists()
