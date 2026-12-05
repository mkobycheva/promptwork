"""Unified CLI and turn schema, exclusively deterministic toy scoring."""
import csv
import json
from pathlib import Path

import pytest
from promptwork.__main__ import main


@pytest.mark.parametrize('axes',['gaussian','observer','hindsight','gaussian,observer',
                                'gaussian,hindsight','observer,hindsight','gaussian,observer,hindsight'])
def test_axis_subsets_share_numeric_turn_schema(tmp_path,axes):
    out=tmp_path/'run'
    flags=['--toy','--no-text'] if axes!='hindsight' else ['--toy']
    main(['score','--axes',axes,*flags,'--run-dir',str(out)])
    with (out/'turns.csv').open() as stream:
        reader=csv.DictReader(stream)
        assert {'conversation_id','source','language','msg_index','user_turn_no',
                'sem_bits','UIG_bits','hs_mean_abs_A_bits'} <= set(reader.fieldnames)
        rows=list(reader)
    assert rows and all(int(r['user_turn_no'])>=1 and int(r['msg_index'])>=0 for r in rows)
    assert all('user_text' not in row and 'text_prefix' not in row for row in rows)
    if 'gaussian' not in axes:assert all(not row['sem_bits'] for row in rows)
    if 'observer' not in axes:assert all(not row['UIG_bits'] for row in rows)
    if 'hindsight' in axes:
        assert any(row['hs_mean_abs_A_bits'] for row in rows)
        assert all(not row['hs_mean_abs_A_bits'] for row in rows if row['user_turn_no']=='1')
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert manifest['status']=='completed' and manifest['wall_seconds']>=0
    assert (out/'run.log').is_file()
    removed = {'TWR','outcome','label','combined_label','JS_shift',
               'model_misinfo_event','max_sim_prev_user','H_before','IGT_user_bits'}
    assert not removed.intersection(reader.fieldnames)
    if 'observer' in axes:
        assert all(not row['UIG_bits'] for row in rows if row['user_turn_no']=='1')
    main(['summarize',str(out)])
    assert (out/'SUMMARY.md').is_file()


@pytest.mark.parametrize('axes',['gaussian','hindsight','gaussian,observer'])
def test_matching_completed_run_resumes_and_changed_parameters_rejected(tmp_path,capsys,axes):
    out=tmp_path/'run'
    args=['score','--axes',axes,'--toy','--run-dir',str(out)]
    if axes!='hindsight':args.append('--no-text')
    main(args)
    before=(out/'turns.csv').read_bytes()
    main([*args,'--resume'])
    assert 'Completed matching run skipped.' in capsys.readouterr().out
    assert before==(out/'turns.csv').read_bytes()
    with pytest.raises(ValueError,match='parameters differ'):
        main([*args,'--resume','--seed','99'])


def test_dispatch_preparation_and_controls_without_loading(monkeypatch):
    from promptwork.loaders import wildchat
    from promptwork.hindsight import controls
    calls=[]
    monkeypatch.setattr(wildchat,'main',lambda argv:calls.append(('prepare',argv)))
    monkeypatch.setattr(controls,'main',lambda argv:calls.append(('controls',argv)))
    main(['prepare','wildchat','--shards','0','--yes'])
    main(['controls','--model','/local/model'])
    assert calls==[('prepare',['--shards','0','--yes']),('controls',['--model','/local/model'])]


def test_observer_hindsight_does_not_require_an_embedding_model(monkeypatch,tmp_path):
    from promptwork import pipeline
    from promptwork.observer import KeywordObserver
    monkeypatch.setattr(pipeline,'real_models',lambda args:(None,KeywordObserver(),
        {'embedder':None,'observer':{'device':'cpu','snapshot_path':'/synthetic/local'},'cuda_device':None}))
    original=pipeline.hindsight_for_judged
    monkeypatch.setattr(pipeline,'hindsight_for_judged',lambda convs,obs,real,seed:
                        original(convs,obs,False,seed))
    out=tmp_path/'run'
    main(['score','--axes','observer,hindsight','--real','--no-text','--run-dir',str(out)])
    manifest=json.loads((out/'run_manifest.json').read_text())
    assert manifest['status']=='completed' and manifest['embedding_norms'] is None
    assert manifest['hindsight']['runtime']['embedding_model_path'] is None
    assert manifest['hindsight']['runtime']['observer_model_path']=='/synthetic/local'


def test_relative_inputs_resolve_against_working_directory(monkeypatch,tmp_path):
    from promptwork.pipeline import parse_args
    monkeypatch.chdir(tmp_path)
    args=parse_args(['--input','input.jsonl','--language','English'])
    assert Path(args.jsonl)==tmp_path/'input.jsonl'
