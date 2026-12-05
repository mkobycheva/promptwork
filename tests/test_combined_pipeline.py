"""Combined orchestration checks; no pretrained models or network access."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('pandas')
pytest.importorskip('matplotlib')

ROOT = Path(__file__).resolve().parents[1]
from promptwork import pipeline as combined
from promptwork import pipeline as support
from promptwork import IGConfig


def write_input(path, reverse=False):
    rows = [{'conversation_hash': f'full-hash-{i:03}', 'language': 'English' if i % 2 else 'French',
             'turns': [{'role': 'user', 'content': 'question apple pear'},
                       {'role': 'assistant', 'content': 'answer apple pear'},
                       {'role': 'user', 'content': 'another fact invoice'},
                       {'role': 'assistant', 'content': 'different final answer'}]} for i in range(30)]
    path.write_text(''.join(json.dumps(row) + '\n' for row in (rows[::-1] if reverse else rows)))
    return rows


def test_final_repeated_answer_targets_actual_last():
    messages = [{'role': 'assistant', 'content': text} for text in ['A', 'B', 'A']]
    candidates, target = support.candidates_for_messages(messages)
    assert [candidate.text for candidate in candidates] == ['A', 'B']
    assert target == 0


def test_combined_selection_shared_sampler_and_order(tmp_path):
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    rows = write_input(a)
    write_input(b, reverse=True)
    selected, counts, languages = support.select_jsonl(a, 'ENGLISH', 5, 42)
    again = support.select_jsonl(b, 'english', 5, 42)[0]
    assert selected == again
    assert selected != support.select_jsonl(a, 'English', 5, 1)[0]
    assert counts == {'scanned': 30, 'language_matched': 15, 'eligible': 15, 'selected': 5}
    assert languages == ['English']
    from promptwork.loaders.selection import select_rows
    expected, _ = select_rows(rows, 'English', 5, 1, 42, 4, 20)
    assert [c['id'] for c in selected] == [r['conversation_hash'] for r in expected]
    assert all(c['id'].startswith('full-hash-') for c in selected)
    with pytest.raises(ValueError, match='explicit'):
        support.select_jsonl(a, 'all', 5, 42)


def test_normalization_and_pinned_local_lookup(monkeypatch):
    import huggingface_hub
    calls = []
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda **kw: calls.append(kw) or '/tmp/snapshot')
    with pytest.raises(ValueError, match='pinned'):
        support.cached_snapshot('a/model', 'main')
    assert support.cached_snapshot('a/model', 'a' * 40) == '/tmp/snapshot'
    assert calls == [{'repo_id': 'a/model', 'revision': 'a' * 40, 'local_files_only': True,
                      'allow_patterns': ['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken']}]


def test_prepare_models_uses_exact_revisions(monkeypatch):
    import huggingface_hub
    from promptwork import models as module
    calls = []
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda **kw: calls.append(kw) or '/tmp/snapshot')
    config = json.loads((ROOT / 'configs/combined_pilot.json').read_text())
    module.prepare_models(config, check_only=True)
    assert len(calls) == 2
    assert all(call['local_files_only'] for call in calls)
    assert [c['revision'] for c in calls] == [config['embed_revision'], config['model_revision']]
    prepared = list(calls)
    calls.clear()
    support.cached_snapshot(config['embed_model'], config['embed_revision'])
    assert calls[0]['allow_patterns'] == prepared[0]['allow_patterns']
    assert calls[0]['local_files_only'] is True



def invoke(monkeypatch, args):
    monkeypatch.setattr(sys, 'argv', ['combined.py', *args])
    combined.main()


def test_toy_artifacts_all_top_random_without_labels_or_thresholds(monkeypatch, tmp_path):
    source = tmp_path / 'input.jsonl'
    write_input(source)
    snapshots = {}
    for mode in ('all', 'top', 'random'):
        run_dir = tmp_path / mode
        invoke(monkeypatch, ['--jsonl', str(source), '--language', 'English', '--limit', '5',
                             '--select', mode, '--screen-top', '2', '--seed', '42',
                             '--run-dir', str(run_dir)])
        import pandas as pd
        screened = pd.read_csv(run_dir / 'screened_turns.csv')
        judged = pd.read_csv(run_dir / 'combined_turns.csv')
        manifest = json.loads((run_dir / 'run_manifest.json').read_text())
        assert manifest['status'] == 'completed'
        assert manifest['input']['sha256'] == support.sha256_file(source)
        assert manifest['ig_config'] == asdict(IGConfig())
        assert len(manifest['judged_hashes']) == (5 if mode == 'all' else 2)
        assert screened.groupby('conversation')['judged'].first().sum() == (5 if mode == 'all' else 2)
        assert list(judged) == combined.COLUMNS
        assert len(screened) == 10
        assert (run_dir / 'axes.png').read_bytes().startswith(b'\x89PNG')
        assert len((run_dir / 'selected_hashes.txt').read_text().splitlines()) == 5
        assert (run_dir / 'run.log').exists()
        assert not (run_dir / 'review.jsonl').exists()
        assert 'thresholds' not in manifest
        assert judged.loc[judged['turn']==1,'forward_bits'].isna().all()
        snapshots[mode] = (screened[['conversation', 'turn', 'information_gain_bits']], manifest)
    for mode in ('top', 'random'):
        assert snapshots['all'][0].equals(snapshots[mode][0])
    explicit = tmp_path / 'all'
    with pytest.raises(FileExistsError):
        invoke(monkeypatch, ['--run-dir', str(explicit)])


def test_config_overrides_and_input_checksum(monkeypatch, tmp_path):
    source = tmp_path / 'input.jsonl'
    write_input(source)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'jsonl': str(source), 'language': 'English', 'limit': 5,
                                  'input_sha256': 'wrong', 'select': 'all'}))
    output = tmp_path / 'failed'
    with pytest.raises(ValueError, match='SHA-256'):
        invoke(monkeypatch, ['--config', str(config), '--limit', '2', '--run-dir', str(output)])
    manifest = json.loads((output / 'run_manifest.json').read_text())
    assert manifest['status'] == 'failed' and manifest['parameters']['limit'] == 2
    assert (output / 'error.txt').exists()


@pytest.mark.parametrize('cache_api', ['native', 'negative_only'])
def test_cached_forward_matches_full_forward_without_download(monkeypatch, cache_api):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    crop_calls = []
    if cache_api == 'negative_only':
        from transformers.cache_utils import DynamicCache
        original_crop = DynamicCache.crop
        def negative_only_crop(cache, count):
            if count >= 0:
                raise ValueError('Only negative removal counts are supported')
            crop_calls.append(count)
            return original_crop(cache, count)
        monkeypatch.setattr(DynamicCache, 'crop', negative_only_crop)
    # Random tiny model, instantiated locally; no from_pretrained/download.
    torch.manual_seed(1)
    config = transformers.Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                     num_hidden_layers=1, num_attention_heads=2,
                                     num_key_value_heads=1, max_position_embeddings=128)
    model = transformers.Qwen2ForCausalLM(config).eval()
    class Tokenizer:
        chat_template = None
        def __call__(self, text, **kwargs):
            return {'input_ids': [ord(c) % 31 + 1 for c in text]}
    forward = support.HFForwardScorer.__new__(support.HFForwardScorer)
    forward.torch, forward.tok, forward.model = torch, Tokenizer(), model
    forward.device, forward.probe = 'cpu', 'answer'
    forward.max_context_tokens = 100
    for norm in ('sum', 'mean'):
        forward.length_norm = norm
        result = support.validate_forward(forward)
        assert result['passed'] and result['max_abs_error'] < 1e-4
        candidates = [support.Candidate('A B C'), support.Candidate('D E F G')]
        messages = [{'role': 'user', 'content': 'Choose the matching option.'}]
        fast = forward.scores(messages, candidates)
        reference = support.reference_forward_scores(forward, messages, candidates)
        np.testing.assert_allclose(fast, reference, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(fast, forward.scores(messages, candidates[::-1])[::-1],
                                   rtol=1e-4, atol=1e-4)
    if cache_api == 'negative_only':
        assert crop_calls and all(count < 0 for count in crop_calls)


@pytest.mark.parametrize('dtype', ['float32','float16','bfloat16'])
def test_real_model_dtype_plumbing_without_weights(monkeypatch,dtype):
    import types
    calls={}
    class Model:
        def __init__(self,device,dtype='fp32'):self.device,self.dtype=device,dtype
        def to(self,**kwargs):self.dtype=kwargs.get('dtype',self.dtype);return self
        def parameters(self):return iter([types.SimpleNamespace(dtype=self.dtype)])
    class Embedding:
        def __init__(self,path,device,batch_size):
            self.model=Model(device);calls['embed']=path;calls['embed_batch_size']=batch_size
    class ForwardScorer:
        @classmethod
        def from_loaded_model(cls,model,tokenizer,**kwargs):
            calls['forward']=(model,kwargs)
            result=cls();result.model=model;result.tok=tokenizer
            result.probe='synthetic';result.device=model.device
            result.length_norm=kwargs['length_norm'];result.max_context_tokens=kwargs['max_context_tokens']
            return result
    torch=types.SimpleNamespace(float32='fp32',float16='fp16',bfloat16='bf16',
        manual_seed=lambda x:calls.update(seed=x),cuda=types.SimpleNamespace(is_available=lambda:True,get_device_name=lambda:'synthetic GPU'),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda:False)))
    monkeypatch.setitem(sys.modules,'torch',torch)
    import promptwork.embedders as embedders
    monkeypatch.setattr(embedders,'SentenceTransformerEmbedder',Embedding)
    def loaded(path,**kwargs):
        calls['loaded']=(path,kwargs);torch.manual_seed(kwargs['seed'])
        return Model(kwargs['device'],getattr(torch,kwargs['dtype'])),types.SimpleNamespace(chat_template='')
    monkeypatch.setattr(support,'load_language_model',loaded)
    monkeypatch.setattr(support,'HFForwardScorer',ForwardScorer)
    monkeypatch.setattr(support,'cached_snapshot',lambda repo,rev:'/cache/'+repo)
    monkeypatch.setattr(support,'validate_forward',lambda o:calls.update(preflight=True) or {'passed':True})
    args=types.SimpleNamespace(device='cuda',seed=42,embed_batch_size=7,embed_model='embedding',embed_revision='a'*40,
        model='forward',model_revision='b'*40,dtype=dtype,max_seq_length=512,
        length_norm='mean',max_context_tokens=3000,temperature=1)
    embed,forward,info=support.real_models(args)
    assert embed.model.dtype=='fp32' and forward.model.dtype==getattr(torch,dtype)
    assert calls['loaded'][1]['device']=='cuda' and calls['seed']==42
    assert calls['forward'][0] is forward.model
    assert ('preflight' in calls)==(dtype=='float32')
    assert info['cuda_device']=='synthetic GPU'
    assert calls['embed_batch_size']==7 and info['embedder']['batch_size']==7
    assert calls['loaded'][1]['dtype']==dtype


@pytest.mark.parametrize('value',[float('nan'),float('inf')])
def test_nonfinite_forward_scores_name_conversation_and_restore(value):
    forward=support.HFForwardScorer.__new__(support.HFForwardScorer)
    original=lambda *args:np.array([value,0.])
    forward.scores=original
    with pytest.raises(support.NonFiniteScores,match='synthetic-id'):
        support.checked_analyze([{'role':'user','content':'u'},
                                 {'role':'assistant','content':'a'},
                                 {'role':'user','content':'u2'}],
                                [support.Candidate('a'),support.Candidate('b')],0,forward,'synthetic-id')
    assert forward.scores is original


def test_qwen25_thinking_keyword_preserves_prompt_ids():
    from promptwork.forward import PROBE_EN
    cache=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
    if not cache.is_dir():pytest.skip('Pinned tokenizer not cached')
    transformers=pytest.importorskip('transformers')
    tok=transformers.AutoTokenizer.from_pretrained(str(cache),local_files_only=True)
    forward=support.HFForwardScorer.__new__(support.HFForwardScorer)
    forward.tok,forward.probe,forward.max_context_tokens=tok,PROBE_EN,3000
    messages=[{'role':'user','content':'u0'},{'role':'assistant','content':'a0'}]
    old_text=tok.apply_chat_template(messages+[{'role':'user','content':PROBE_EN}],
                                    tokenize=False,add_generation_prompt=True)
    old_ids=tok(old_text,add_special_tokens=False)['input_ids'][-3000:]
    assert forward._prompt_ids(messages)==old_ids


def test_hindsight_reuses_loaded_objects_and_returns_only_two_metrics(monkeypatch):
    from promptwork.hindsight.scorer import HFBackend
    import types
    model=types.SimpleNamespace(parameters=lambda:iter([types.SimpleNamespace(device='cpu')]))
    tokenizer=object()
    backend=HFBackend.from_loaded_model(model,tokenizer)
    assert backend.model is model and backend.tokenizer is tokenizer
    c={'id':'synthetic','language':'English','messages':[{'role':r,'content':v}
       for r,v in [('user','u0'),('assistant','AZB'),('user','signal'),('assistant','a1')]]}
    values,info=support.hindsight_for_judged([c],None,False)
    assert list(values)==[('synthetic',2)] and len(values['synthetic',2])==2
    assert info['batch_size']==1 and 'null_control' not in info


def test_hindsight_figure_and_columns(monkeypatch,tmp_path):
    out=tmp_path/'run'
    invoke(monkeypatch,['--hindsight','--no-text','--run-dir',str(out)])
    import pandas as pd
    df=pd.read_csv(out/'combined_turns.csv')
    assert list(df)==combined.COLUMNS+support.HINDSIGHT_COLUMNS
    assert df.loc[df['turn']==1,support.HINDSIGHT_COLUMNS].isna().all().all()
    assert df['hindsight_abs_bits_per_token'].notna().any()
    for name in ['axes.png','three_axes.png']:
        assert (out/name).read_bytes().startswith(b'\x89PNG')
    assert not {'label','combined_label','TWR','outcome'}.intersection(df.columns)


def test_judged_only_hindsight_alignment_and_privacy(monkeypatch,tmp_path,capsys):
    source=tmp_path/'input.jsonl';original=write_input(source)
    for row in original:row['turns'][1]['content']='Z'*600
    source.write_text(''.join(json.dumps(r)+'\n' for r in original))
    judged=[];checked=combined.checked_analyze
    def observe(messages,candidates,target,forward,identifier):
        judged.append(identifier)
        return checked(messages,candidates,target,forward,identifier)
    monkeypatch.setattr(combined,'checked_analyze',observe)
    score=combined.hindsight_for_judged
    def measured(conversations,*args):
        assert [c['id'] for c in conversations]==judged
        return score(conversations,*args)
    monkeypatch.setattr(combined,'hindsight_for_judged',measured)
    out=tmp_path/'run'
    invoke(monkeypatch,['--jsonl',str(source),'--language','English','--limit','5',
        '--select','top','--screen-top','2','--hindsight','--no-text','--run-dir',str(out)])
    import pandas as pd
    df=pd.read_csv(out/'combined_turns.csv')
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert set(df['conversation'])==set(judged) and len(judged)==2
    assert len(df)==4 and df.loc[df['turn']==1,support.HINDSIGHT_COLUMNS].isna().all().all()
    later=df[df['turn']==2]
    assert later[support.HINDSIGHT_COLUMNS].notna().all().all()
    assert not {'hs_n_tokens','hs_truncated','hs_mean_abs_A_null_bits','hs_specificity_bits'}.intersection(df.columns)
    assert manifest['hindsight']['summary']['turns_with_hindsight']==2
    assert manifest['hindsight']['summary']['turns_without_hindsight']==2
    output=capsys.readouterr().out
    text=(out/'combined_turns.csv').read_text()
    for row in original:
        for turn in row['turns']:
            if turn['role']=='user':assert turn['content'] not in output and turn['content'] not in text
    assert 'Conversations: eligible=' in output
    assert 'question apple pear' not in (out/'run.log').read_text()


def test_hindsight_nonfinite_guard_names_conversation(monkeypatch):
    import promptwork.hindsight as hs
    class Invalid(hs.FakeBackend):
        def batch_token_logprobs(self,prompts,responses):
            return [np.full(len(r),np.nan) for r in responses]
    monkeypatch.setattr(hs,'FakeBackend',Invalid)
    c={'id':'synthetic-id','language':'English','messages':[{'role':r,'content':v}
       for r,v in [('user','u0'),('assistant','a0'),('user','u1')]]}
    with pytest.raises(ValueError,match='synthetic-id'):
        support.hindsight_for_judged([c],None,False)


def test_numeric_panel_has_no_labels_or_nonzero_thresholds():
    import matplotlib.pyplot as plt
    import pandas as pd
    from promptwork.plotting import _panel
    frame = pd.DataFrame({'information_gain_bits':[1,2,3], 'forward_bits':[None,-1,1]})
    fig, ax = plt.subplots()
    _panel(ax, frame, 'information_gain_bits', 'forward_bits', 'Gaussian', 'ForwardScorer')
    assert len(ax.collections[0].get_offsets()) == 2
    assert ax.get_legend() is None
    assert len(ax.lines) == 1 and list(ax.lines[0].get_ydata()) == [0,0]
    assert 'n=2' in ax.get_title()
    plt.close(fig)


def test_colab_cells_are_plain_and_output_free():
    import ast
    notebook=json.loads((ROOT/'colab/combined.ipynb').read_text())
    for cell in notebook['cells']:
        assert cell['cell_type']=='code' and cell['execution_count'] is None and not cell['outputs']
        ast.parse(''.join(cell['source']))
    setup=''.join(notebook['cells'][0]['source'])
    values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id in ('LIMIT','SELECT','TOP','SEED')}
    assert values=={'LIMIT':200,'SELECT':'top','TOP':20,'SEED':42}
    run=''.join(notebook['cells'][4]['source'])
    assert 'islice(src, 200)' in run
    assert all(flag in run for flag in ['--axes','information-gain,forward,hindsight','--no-text','--select','--screen-top','--seed'])
    view=''.join(notebook['cells'][5]['source'])
    assert 'read_csv' not in view and 'review.jsonl' not in view and 'selected_dialogues' not in view


def test_numeric_comparison_preserves_missing_first_turn(tmp_path):
    from promptwork.reporting import read_rows, compare
    import pandas as pd
    a, b = tmp_path/'a', tmp_path/'b'
    for folder in (a,b):
        folder.mkdir()
        pd.DataFrame({'conversation':['invented']*2,'turn':[1,2],
                      'information_gain_bits':[1.,2.],'forward_bits':[None,.25]}).to_csv(
                          folder/'combined_turns.csv', index=False)
    result = compare(read_rows(a), read_rows(b))
    assert result['information_gain_bits_mismatches'] == result['forward_bits_mismatches'] == 0
    assert 'label_mismatches' not in result
    rows = read_rows(b)
    rows['invented',1] = (1.,0.)
    assert compare(read_rows(a), rows)['forward_bits_mismatches'] == 1
