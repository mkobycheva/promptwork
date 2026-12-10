"""Shared-axis orchestration with fake token scores only; no model execution."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import types
import numpy as np
import pandas as pd
import pytest
from promptwork import pipeline, IGConfig
from promptwork.__main__ import main
from promptwork.reporting import TURN_COLUMNS, SCORE_COLUMNS, read_rows, compare
from promptwork.token_scoring import FakeBackend, HFBackend


def write_input(path):
    rows=[{'conversation_hash':f'c{i:03}','language':'English','source':'fixture','reference_answer':'AZB',
           'turns':[{'role':r,'content':v} for r,v in
               [('user','question'),('assistant','AZB'),('user','signal'),('assistant','AZB')]]}
          for i in range(12)]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return rows


@pytest.mark.parametrize('mode',['all','top','random'])
def test_selection_and_one_score_table(tmp_path,mode,capsys):
    path=tmp_path/'input.jsonl';write_input(path);out=tmp_path/'run'
    main(['score','--axes','information-gain,forward,hindsight','--toy','--input',str(path),
          '--language','English','--limit','5','--select',mode,'--screen-top','2',
          '--seed','42','--run-dir',str(out),'--no-text'])
    frame=pd.read_csv(out/'turns.csv');manifest=json.loads((out/'run_manifest.json').read_text())
    assert list(frame)==TURN_COLUMNS and len(frame)==10
    assert manifest['status']=='completed' and manifest['ig_config']==asdict(IGConfig())
    assert len(manifest['judged_hashes'])==(5 if mode=='all' else 2)
    assert frame.loc[frame.user_turn_no==1,'forward_bits_per_token'].isna().all()
    judged=frame[frame.conversation_id.isin(manifest['judged_hashes']) & (frame.user_turn_no==2)]
    assert len(judged)==(5 if mode=='all' else 2)
    assert judged[['forward_bits_per_token','hindsight_bits_per_token']].notna().all().all()
    assert frame['information_gain_bits'].notna().all()
    assert not {'combined_turns.csv','screened_turns.csv','review.jsonl'}.intersection(p.name for p in out.iterdir())
    for name in ('axes.png','three_axes.png'):assert (out/name).read_bytes().startswith(b'\x89PNG')
    assert len((out/'selected_hashes.txt').read_text().splitlines())==5
    assert 'question' not in capsys.readouterr().out and 'AZB' not in (out/'run.log').read_text()


def test_shared_model_objects_dtype_seed_and_device(monkeypatch):
    calls={}
    class Model:
        config=types.SimpleNamespace(max_position_embeddings=4096)
        def parameters(self):return iter([types.SimpleNamespace(device='cpu')])
    model=Model();tokenizer=types.SimpleNamespace(model_max_length=8192)
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_name=lambda:'fake')))
    backend=HFBackend.from_loaded_model(model,tokenizer)
    assert backend.model is model and backend.tokenizer is tokenizer and backend.max_sequence_tokens==4096
    monkeypatch.setattr(pipeline,'device_name',lambda d:'cpu')
    monkeypatch.setattr(pipeline,'cached_snapshot',lambda repo,rev:repo)
    monkeypatch.setattr(pipeline,'load_embedder',lambda p,**kw:calls.update(embed=kw) or object())
    def load(path,**kw):calls['load']=kw;return model,tokenizer
    monkeypatch.setattr(pipeline,'load_language_model',load)
    args=pipeline.parse_args(['--model','synthetic','--embed-batch-size','7','--dtype','float16','--seed','42'])
    embed,shared,info=pipeline.real_models(args)
    assert shared.model is model and shared.tokenizer is tokenizer
    assert calls['load']=={'device':'cpu','dtype':'float16','seed':42}
    assert calls['embed']['batch_size']==7
    assert info['language_model']['dtype']=='float16'


def test_model_axes_do_not_load_embedding_model(monkeypatch,tmp_path):
    monkeypatch.setattr(pipeline,'real_models',lambda a:(None,FakeBackend(),{'language_model':{'snapshot_path':'synthetic'}}))
    fixtures=pipeline.load_fixtures()
    fixtures[0]['reference_answer']='AZB'
    monkeypatch.setattr(pipeline,'load_fixtures',lambda:fixtures)
    out=tmp_path/'run'
    main(['score','--axes','forward,hindsight','--real','--dtype','float16','--run-dir',str(out)])
    frame=pd.read_csv(out/'turns.csv')
    assert frame.information_gain_bits.isna().all()
    assert frame.forward_bits_per_token.notna().any() and frame.hindsight_bits_per_token.notna().any()


def test_checksum_failure_and_resume(tmp_path):
    source=tmp_path/'input.jsonl';write_input(source)
    config=tmp_path/'config.json';config.write_text(json.dumps({'jsonl':str(source),'language':'English','input_sha256':'wrong'}))
    out=tmp_path/'failed'
    with pytest.raises(ValueError,match='SHA-256'):
        main(['score','--config',str(config),'--toy','--run-dir',str(out)])
    assert json.loads((out/'run_manifest.json').read_text())['status']=='failed'
    assert (out/'error.txt').read_text()=='ValueError'


def test_numeric_comparison_includes_five_scores_and_missing_values(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    for path in (a,b):
        path.mkdir()
        pipeline.write_turns(path,[{'conversation_id':'synthetic','source':'fixture','language':'English',
                                  'msg_index':0,'user_turn_no':1,'config':'default','information_gain_bits':1.}])
    first,second=read_rows(a),read_rows(b)
    result=compare(first,second)
    assert all(result[k+'_mismatches']==0 for k in SCORE_COLUMNS)
    second['synthetic',0,'default']=(1.,0.,None,None,None)
    assert compare(first,second)['forward_bits_per_token_mismatches']==1


def test_all_48_synthetic_dialogues_align_both_directions(tmp_path):
    source=tmp_path/'synthetic.jsonl'
    source.write_bytes((Path(__file__).resolve().parents[1]/'data/synthetic_dialogues.jsonl').read_bytes())
    out=tmp_path/'run'
    args=['score','--axes','information-gain,forward,hindsight','--toy','--input',str(source),
          '--language','English','--limit','48','--select','all','--seed','42','--run-dir',str(out)]
    main(args)
    frame=pd.read_csv(out/'turns.csv')
    assert len(frame)==144 and len(frame.conversation_id.unique())==48
    assert frame.loc[frame.user_turn_no==1,['forward_bits_per_token','hindsight_bits_per_token']].isna().all().all()
    assert set(frame.msg_index)=={0,2,4} and set(frame.user_turn_no)=={1,2,3}
    for axis in ('forward','hindsight'):
        assert frame.loc[frame.user_turn_no>1,axis+'_bits_per_token'].notna().all()
        assert frame.loc[frame.user_turn_no>1,axis+'_skip_reason'].isna().all()
    assert not {'controls.csv','controls_SUMMARY.md','controls_manifest.json'}.intersection(p.name for p in out.iterdir())
    assert (out/'three_axes.png').exists() and (out/'axes.png').exists()
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert manifest['input']['sha256']==pipeline.sha256_file(source)
    assert len(manifest['judged_hashes'])==48
    before=(out/'turns.csv').read_bytes()
    main([*args,'--resume'])
    assert (out/'turns.csv').read_bytes()==before
    with pytest.raises(FileExistsError):main(args)
    source.write_text(source.read_text()+'\n')
    with pytest.raises(ValueError,match='Input changed'):
        main([*args,'--resume'])


def test_failed_joint_preflight_stops_before_scoring(monkeypatch,tmp_path):
    monkeypatch.setattr(pipeline,'preflight',lambda *a:{'passed':False,'max_abs_difference':.5})
    out=tmp_path/'run'
    with pytest.raises(RuntimeError,match='preflight'):
        main(['score','--toy','--preflight','--run-dir',str(out)])
    assert json.loads((out/'run_manifest.json').read_text())['status']=='failed'
    assert not (out/'turns.csv').exists()


def test_nonfinite_joint_scores_abort_and_record_conversation(monkeypatch,tmp_path):
    class Invalid(FakeBackend):
        def token_logprobs(self,p,r):return np.full(len(r),np.nan)
    monkeypatch.setattr(pipeline,'FakeBackend',Invalid)
    path=tmp_path/'input.jsonl';write_input(path);out=tmp_path/'failed'
    with pytest.raises(ValueError,match='conversation c'):
        main(['score','--axes','forward','--toy','--input',str(path),'--language','English',
              '--limit','1','--select','all','--run-dir',str(out)])
    error=json.loads((out/'run_manifest.json').read_text())['error']
    expected=(out/'selected_hashes.txt').read_text().split('\t')[0]
    assert error['type']=='ValueError' and error['conversation_id']==expected
    assert not (out/'turns.csv').exists()


def test_embedded_reference_no_fallback_and_labels_survive_snapshot(tmp_path):
    from promptwork.reporting import report_data
    from promptwork.loaders import read_jsonl
    source=tmp_path/'input.jsonl'
    rows=write_input(source)[:2]
    rows[0]['turns'][2]['labels']={'contribution':False,'intent':'original'}
    rows[0]['reference_answer']='AZB'
    rows[0]['turns'][-1]['content']='Different logged answer'
    del rows[1]['reference_answer']
    source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    out=tmp_path/'run'
    main(['score','--axes','information-gain,forward,hindsight','--toy','--input',str(source),
          '--language','English','--limit','2','--select','all','--run-dir',str(out)])
    frame=pd.read_csv(out/'turns.csv').set_index(['conversation_id','msg_index'])
    assert frame.loc[('c000',2),'forward_bits_per_token']>0
    assert frame.loc[('c001',2),'forward_skip_reason']=='no_reference'
    assert pd.isna(frame.loc[('c001',2),'forward_bits_per_token'])
    assert pd.notna(frame.loc[('c001',2),'hindsight_bits_per_token'])
    snapshot={r['id']:r for r in read_jsonl(out/'selected_dialogues.jsonl')}
    assert snapshot['c000']['reference_answer']=='AZB'
    assert snapshot['c000']['turns'][2]['labels']==rows[0]['turns'][2]['labels']
    source.unlink()
    groups={g['id']:g for g in report_data(out)['dialogues']}
    assert groups['c000']['contributions']=={'2':False}
    assert groups['c001']['contributions']=={}
