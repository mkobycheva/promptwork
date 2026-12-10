"""Forward influence uses the same token log-ratio arithmetic as hindsight."""
import math
import numpy as np
import pytest
from promptwork import forward
from promptwork.hindsight import extract_interactions as hindsight_interactions
from promptwork.token_scoring import FakeBackend, SkipScoring, prepare_pair


def conversation(contents=('u0','AZB','signal','a1','u2','AZB')):
    return {'id':'invented','source':'fixture','language':'English','reference_answer':'AZB','turns':[
        {'role':'user' if i%2==0 else 'assistant','content':t} for i,t in enumerate(contents)]}


def test_explicit_reference_and_original_user_indices():
    c=conversation(('u0','A','u1','B','u2','different final answer'))
    c['reference_answer']='A'*400
    items=forward.extract_interactions([c])
    assert [(i.msg_index,i.user_turn_no) for i in items]==[(2,2),(4,3)]
    assert all(i.response=='A'*400 for i in items)
    assert items[0].history==c['turns'][:2]
    del c['reference_answer']
    assert forward.reference_answer(c) is None
    assert forward.extract_interactions([c])==[]


def test_signed_and_absolute_means_no_candidate_normalization():
    c=conversation()
    backend=FakeBackend()
    items=forward.extract_interactions([c])
    rows=forward.score_interactions(items,backend)
    assert rows[0]['mean_A']==rows[0]['mean_abs_A']==.25
    assert rows[0]['mean_A_bits']==pytest.approx(.25/math.log(2))
    # Prior signal remains in the second window; adding u2 has no further effect.
    assert rows[1]['mean_A']==rows[1]['mean_abs_A']==0
    p=forward.prepare(items[0],backend.tokenizer)
    assert p.response==backend.tokenizer('AZB</s>')['input_ids']
    np.testing.assert_array_equal(backend.token_logprobs(p.after_prompt,p.response)-
                                  backend.token_logprobs(p.base_prompt,p.response),[0,1,0,0])


def test_shared_history_window_is_fixed_before_followup():
    c=conversation(('old','old answer','u1','a1','u2','a2','signal','AZB'))
    item=forward.extract_interactions([c],5)[-1]
    assert item.history==c['turns'][2:6]
    hs=hindsight_interactions([c],5)[-1]
    assert hs.history==c['turns'][0:5]
    backend=FakeBackend()
    pair=forward.prepare(item,backend.tokenizer)
    expected=backend.tokenizer.apply_chat_template([*item.history,{'role':'user','content':forward.FORWARD_PROBE}],tokenize=False,add_generation_prompt=True)
    assert pair.base_prompt==backend.tokenizer(expected)['input_ids']
    with pytest.raises(SkipScoring,match='prompt_limit'):
        forward.prepare(item,backend.tokenizer,max_prompt_tokens=len(pair.base_prompt))
    # No retry with a smaller history; the prepared item is unchanged.
    assert item.history==c['turns'][2:6]


def test_limits_skip_complete_response_and_model_context():
    backend=FakeBackend()
    item=forward.extract_interactions([conversation()])[0]
    rows=forward.score_interactions([item],backend,max_response_tokens=3)
    assert rows[0]['skip_reason']=='response_limit' and rows[0]['mean_A'] is None
    pair=forward.prepare(item,backend.tokenizer)
    with pytest.raises(SkipScoring,match='model_context_limit'):
        forward.prepare(item,backend.tokenizer,max_sequence_tokens=len(pair.after_prompt)+len(pair.response)-1)
    with pytest.raises(ValueError):
        prepare_pair(backend.tokenizer,item.history,item.history,'a',max_prompt_tokens=0)


def test_no_reference_first_user_and_invalid_history():
    c=conversation(('u0','a0'))
    assert forward.extract_interactions([c])==[]
    assert forward.extract_interactions([{'id':'x','source':'fixture','language':'English',
        'turns':[{'role':'user','content':'u'},{'role':'assistant','content':' '},
                 {'role':'user','content':'u2'}]}])==[]
    c['turns'].insert(1,{'role':'user','content':'another'})
    assert forward.extract_interactions([c])==[]


def test_both_passes_receive_identical_response_ids_and_nonfinite_guard():
    class Recording(FakeBackend):
        def __init__(self):super().__init__();self.responses=[]
        def token_logprobs(self,p,r):
            self.responses.append(r)
            return super().token_logprobs(p,r)
    backend=Recording();items=forward.extract_interactions([conversation()])[:1]
    forward.score_interactions(items,backend)
    assert len(backend.responses)==2 and backend.responses[0] is backend.responses[1]
    class Invalid(FakeBackend):
        def token_logprobs(self,p,r):return np.full(len(r),np.nan)
    with pytest.raises(ValueError,match='invented'):
        forward.score_interactions(items,Invalid())
