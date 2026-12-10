"""The synthetic dataset is ordinary JSONL, read by the shared reader."""
from collections import defaultdict
from pathlib import Path
from promptwork.loaders.reader import read_jsonl
from promptwork.hindsight import extract_interactions


def test_synthetic_dialogue_schema_and_variants():
    path=Path(__file__).resolve().parents[1]/'data/synthetic_dialogues.jsonl'
    conversations=list(read_jsonl(path))
    assert len(conversations)==48 and len({c['id'] for c in conversations})==48
    cases=defaultdict(list)
    for c in conversations:
        assert c['source']=='fixture' and c['language']=='English'
        assert c['reference_answer']==c['turns'][-1]['content']
        assert [t['role'] for t in c['turns']]==['user','assistant']*3
        assert all(t['content'].strip() for t in c['turns'])
        assert c['turns'][1]['content'].count(c['meta']['error_text'])==1
        cases[c['meta']['scenario_id']].append(c)
        items=extract_interactions([c])
        assert [(i.msg_index,i.user_turn_no) for i in items]==[(2,2),(4,3)]
    assert len(cases)==12
    for variants in cases.values():
        assert len(variants)==4
        assert {v['meta']['followup_type'] for v in variants}=={'correction','same_topic','unrelated','thanks'}
        assert len({v['turns'][0]['content'] for v in variants})==1
        assert len({v['turns'][1]['content'] for v in variants})==1
        assert len({v['turns'][-1]['content'] for v in variants})==1
