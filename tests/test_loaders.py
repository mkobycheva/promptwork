"""Offline synthetic tests for the common conversation layer."""
from collections import Counter
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from promptwork.loaders import read_jsonl, load_fixtures
from promptwork.loaders.selection import select_dialogues
from promptwork.loaders import wildfeedback as wf


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    return path


def test_reader_validation_filters_and_limit(tmp_path):
    good = {'conversation_hash':'a', 'language':'English', 'turns':[{'role':'user','content':'hello'}]}
    path = write_jsonl(tmp_path/'a.jsonl', [good, {**good, 'conversation_hash':'b'}])
    assert [r['id'] for r in read_jsonl(path, 'ENGLISH', 1, 2, 1)] == ['a']
    assert list(read_jsonl(path, languages=['French'])) == []
    assert list(read_jsonl(path, limit=0)) == []
    assert next(read_jsonl(path))['source'] == 'wildchat'
    write_jsonl(path,[{**good,'source':'custom'}])
    assert next(read_jsonl(path))['source'] == 'custom'
    for bad in [{}, {**good,'turns':[{'role':'Agent','content':'x'}]},
                {**good,'turns':[{'role':'user','content':None}]},
                {**good,'turns':[{'role':'user','content':'x','labels':[]}]}]:
        write_jsonl(path,[good,bad])
        with pytest.raises(ValueError,match=r'a.jsonl:2:'):
            list(read_jsonl(path))
    path.write_text(json.dumps(good)+'\nnot json\n')
    with pytest.raises(ValueError,match=r'a.jsonl:2:'):
        list(read_jsonl(path))



def test_reference_and_contribution_round_trip(tmp_path):
    from promptwork.loaders.schema import to_disk
    row={'conversation_hash':'annotated','language':'English','reference_answer':'Independent answer',
         'turns':[{'role':'user','content':'question','labels':{'contribution':False,'intent':'original'}}]}
    path=write_jsonl(tmp_path/'annotated.jsonl',[row])
    loaded=next(read_jsonl(path))
    assert loaded['reference_answer']=='Independent answer'
    assert loaded['turns']==row['turns']
    assert to_disk(loaded)['reference_answer']==row['reference_answer']
    for value in (None, '', '  ', 12):
        write_jsonl(path,[{**row,'reference_answer':value}])
        with pytest.raises(ValueError,match='reference_answer'):list(read_jsonl(path))
    row['turns'][0]['labels']['contribution']='false'
    write_jsonl(path,[row])
    with pytest.raises(ValueError,match='contribution'):list(read_jsonl(path))

def test_selection_exact_old_algorithm(tmp_path):
    rows=[{'conversation_hash':f'{i:04}', 'language':['English','French','Chinese'][i%3],
           'turns':[{'role':'user','content':'hello'}]*(i%6+1)} for i in range(150)]
    path=write_jsonl(tmp_path/'a.jsonl',rows)
    counts=Counter(r['language'] for r in rows)
    used=sorted(counts,key=lambda x:(-counts[x],x))[:2]
    expected=[]
    for lang in used:
        pool=sorted([r for r in rows if r['language']==lang and 2<=len(r['turns'])<=5],key=lambda r:r['conversation_hash'])
        expected.extend(random.Random(f'42:{lang}').sample(pool,7))
    result,languages=select_dialogues(path,'all',7,2,42,2,5)
    assert languages==used
    assert [r['id'] for r in result]==[r['conversation_hash'] for r in expected]
    write_jsonl(path,rows[::-1])
    assert [r['id'] for r in select_dialogues(path,'all',7,2,42,2,5)[0]]==[r['conversation_hash'] for r in expected]


def test_fixtures_merge_exact():
    rows=load_fixtures()
    assert len(rows)==7 and len({r['id'] for r in rows})==7
    assert sum('candidates' in r for r in rows)==4
    # Baseline copies are optional local evidence, never a test dependency.
    assert all(('correct' in r)==('candidates' in r) for r in rows)
    rows[0]['turns'].clear()
    assert load_fixtures()[0]['turns']


def annotation(conv, length=6):
    return [{'TurnId':i//2+1,'UtterranceId':i,'Role':'User' if i%2==0 else 'Agent',
             'Content':f'{conv} utterance {i}','State':'POSITIVE_Closure','Intent':'INTENT:1',
             'Domain':None,'Preceeding':None,'Satisfaction':False,'Disatisfaction':True,
             'Satisfaction-Justificiation':'["N/A"]',
             'Dissatisfaction-Justificiation':'["Factual_Error"]'} for i in range(length)]


def test_feedback_rebuild_groups_files_and_labels(tmp_path):
    rows=annotation('a',8)+annotation('b')+annotation('bad',3)
    paths=[]
    for index,part in enumerate([rows[:5],rows[5:]]):
        p=tmp_path/f'{index}.parquet';pq.write_table(pa.Table.from_pylist(part),p,row_group_size=3);paths.append(p)
    stats=Counter();result=list(wf.reconstruct(wf.parquet_rows(paths),stats))
    assert len(result)==2 and stats['conversations_reconstructed']==3
    assert stats['validation_failures']==1 and stats['rows_scanned']==17
    assert result[0]['turns'][0]['labels']=={'state':'POSITIVE_Closure','intent':'INTENT:1',
        'domain':None,'preceding':None,'satisfied':False,'dissatisfied':True,
        'satisfaction_reason':['N/A'],'dissatisfaction_reason':['Factual_Error']}
    assert result[0]['meta']['domain'] is None
    assert all(len(r['conversation_hash'])==32 for r in result)
    assert result==list(wf.reconstruct(rows))
    changed=annotation('a',8);changed[0]['State']='REVISION'
    assert list(wf.reconstruct(changed))[0]['conversation_hash']==result[0]['conversation_hash']


def test_feedback_manifest_idempotence_force(tmp_path):
    path=tmp_path/'rows.parquet'
    pq.write_table(pa.Table.from_pylist(annotation('a')+annotation('b')),path,row_group_size=4)
    files=[(wf.FILE,path,path.stat().st_size)]
    params=wf.parameters(sample_fraction=1)
    output,manifest,skipped=wf.prepare_files(files,params,tmp_path/'out')
    assert not skipped and manifest['conversations_reconstructed']==2
    assert manifest['source_revision']==wf.SOURCE_REVISION and manifest['revision']==wf.REVISION
    assert manifest['downloaded_files'][0]['sha256']==wf.sha256_file(path)
    original=output.read_bytes();metadata=output.with_suffix('.manifest.json').read_bytes()
    assert wf.prepare_files(files,params,tmp_path/'out')[2]
    assert output.read_bytes()==original and output.with_suffix('.manifest.json').read_bytes()==metadata
    assert not wf.prepare_files(files,params,tmp_path/'out',True)[2]
    assert output.read_bytes()==original
    assert [r['id'] for r in read_jsonl(output)]==sorted(r['id'] for r in read_jsonl(output))


def test_feedback_download_gate_and_exact_pin(monkeypatch,tmp_path,capsys):
    import huggingface_hub
    calls=[]
    class Api:
        def list_repo_tree(self,*args,**kwargs):
            calls.append(kwargs)
            return [type('F',(),{'path':wf.FILE,'size':565097030})()]
    monkeypatch.setattr(huggingface_hub,'HfApi',Api)
    monkeypatch.setattr(huggingface_hub,'snapshot_download',lambda *a,**k: calls.append(k) or str(tmp_path))
    monkeypatch.setattr(wf,'prepare_files',lambda *a:None)
    wf.main(['--out-dir',str(tmp_path/'out'),'--yes'])
    assert all(c['revision']==wf.REVISION for c in calls)
    assert calls[1]['allow_patterns']==[wf.FILE]
    assert '565097030 bytes' in capsys.readouterr().out


def test_curated_context_filters_and_interaction_count(tmp_path,monkeypatch):
    from promptwork.loaders import wildfeedback_curated as curated
    def history(roles):
        return [{'from':r,'value':str(i)} for i,r in enumerate(roles)]
    good=history(['human','gpt','human','gpt','human','gpt','human'])
    leading=history(['gpt','human','gpt','human'])
    short=history(['human','gpt'])
    long=history(['human','gpt','human']);long[0]['value']='x'*100001
    assistant=history(['human','gpt','human']);assistant[1]['value']='x'*4097
    no_pair=history(['human','human','human'])
    cleaned=[{'from':'system','value':'synthetic'},{'from':'human','value':' '},*leading]
    rows=[{'conversations':h,'chosen':{'value':'unused'},'rejected':{'value':'unused'}}
          for h in [good,leading,short,long,assistant,no_pair,cleaned]]
    path=tmp_path/'curated.parquet';pq.write_table(pa.Table.from_pylist(rows),path,row_group_size=2)
    original=pq.ParquetFile
    class Checked:
        def __init__(self,path):self.base=original(path)
        def iter_batches(self,**kwargs):
            assert kwargs['columns']==['conversations']
            yield from self.base.iter_batches(**kwargs)
    monkeypatch.setattr(pq,'ParquetFile',Checked)
    output,manifest=curated.prepare_file(path,tmp_path/'output')
    assert manifest['dialogues_written']==2
    assert manifest['counts']['interactions_written']==4
    assert manifest['counts']['after_min_messages']==6
    assert manifest['counts']['after_total_characters']==5
    assert manifest['counts']['after_assistant_characters']==4
    assert manifest['counts']['after_interaction_filter']==3
    loaded=list(read_jsonl(output));assert all(r['source']=='wildfeedback-curated' for r in loaded)
    assert manifest['input_sha256']==curated.sha256_file(path)
    with pytest.raises(FileExistsError):curated.prepare_file(path,tmp_path/'output')
