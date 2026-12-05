"""Gaussian gains and internal weighting; results expose only index, role and IG."""
from dataclasses import asdict, replace
import subprocess
import sys
import numpy as np
import pytest
from promptwork import HashingEmbedder, IGConfig, score_dialogue
from promptwork.gaussian.core import GaussianPosterior, ReferenceGaussianPosterior
from promptwork.gaussian.segment import split_evidence


def turn(role, text):
    return {'role': role, 'content': text}


@pytest.fixture
def updates(monkeypatch):
    """Observe actual precision weights without restoring diagnostic API fields."""
    captured = []
    original = GaussianPosterior.update
    def record(posterior, z, alpha):
        captured.append(np.asarray(alpha).copy())
        return original(posterior, z, alpha)
    monkeypatch.setattr(GaussianPosterior, 'update', record)
    return captured


def test_novelty_determinism():
    turns = [turn('user', s) for s in ['apple pear orchard', 'apple pear orchard', 'invoice tax accounting']]
    a = score_dialogue(turns, HashingEmbedder())
    assert a == score_dialogue(turns, HashingEmbedder())
    assert a.turns[1].information_gain_nats < a.turns[2].information_gain_nats
    assert set(asdict(a)) == {'turns'}
    assert all(set(asdict(t)) == {'index','role','information_gain_nats'} for t in a.turns)


@pytest.mark.parametrize('mode', ['none', 'first_user', 'previous_assistant'])
def test_modes(mode, updates):
    turns = [turn('user', 'apple pear orchard'), turn('assistant', 'invoice tax accounting'),
             turn('user', 'apple pear orchard'), turn('user', 'invoice tax accounting'),
             turn('user', 'Дякую, ок')]
    config = IGConfig(user_relevance=mode)
    result = score_dialogue(turns, HashingEmbedder(), config)
    weights = [a[0] * config.sigma_sq for a in updates]
    assert weights[0] == 1
    if mode == 'none':
        assert all(weights[i] == 1 for i in [0,2,3,4])
    elif mode == 'first_user':
        assert weights[2] > weights[3]
    else:
        assert weights[3] > weights[4] and weights[4] == 0
        assert result.turns[4].information_gain_nats == 0


def test_latest_anchor_and_consecutive_users(updates):
    turns = [turn('user', 'apple pear orchard'), turn('assistant', 'apple pear orchard'),
             turn('system', 'ignored anchor'), turn('assistant', 'invoice tax accounting'),
             turn('user', 'invoice tax accounting'), turn('user', 'invoice tax accounting'),
             turn('user', 'apple pear orchard')]
    config = IGConfig(user_relevance='previous_assistant')
    result = score_dialogue(turns, HashingEmbedder(), config)
    assert [t.index for t in result.turns] == [0,1,3,4,5,6]
    assert updates[3].tolist() == updates[4].tolist() == [1 / config.sigma_sq]
    assert updates[5].tolist() == [0]


def test_assistant_weights_independent_and_paper_reference(updates):
    turns = [turn('user', 'apple pear orchard'), turn('assistant', 'apple pear orchard'),
             turn('user', 'invoice tax accounting'), turn('assistant', 'invoice tax accounting')]
    embedder = HashingEmbedder(32)
    for mode in ('none','first_user','previous_assistant'):
        score_dialogue(turns, embedder, IGConfig(user_relevance=mode))
    for i in [1,3]:
        np.testing.assert_array_equal(updates[i], updates[4+i])
        np.testing.assert_array_equal(updates[i], updates[8+i])
    config = IGConfig(state_roles='assistant_only', keep_short_turns=False)
    results = [score_dialogue(turns, embedder, replace(config, user_relevance=m))
               for m in ['none','first_user','previous_assistant']]
    assert results[0] == results[1] == results[2]
    reference = ReferenceGaussianPosterior(32)
    for input_turn, scored in zip(turns, results[0].turns):
        if input_turn['role'] == 'user':
            assert scored.information_gain_nats == 0
            anchor = embedder.embed([input_turn['content']])[0]
        else:
            z = embedder.embed(split_evidence(input_turn['content'], keep_short_turns=False))
            cosine = (z @ anchor) / (np.linalg.norm(z, axis=1) * np.linalg.norm(anchor))
            w = np.maximum(0, cosine)
            w[w < config.eta] = 0
            assert scored.information_gain_nats == pytest.approx(reference.update(z, w / config.sigma_sq))


class SpyEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return HashingEmbedder(32).embed(texts)


def test_batch_dedup_and_full_anchors():
    spy = SpyEmbedder()
    text = 'First evidence sentence. Second evidence sentence.'
    score_dialogue([turn('user', text), turn('assistant', text)], spy)
    assert spy.calls == [['First evidence sentence.', 'Second evidence sentence.', text]]


def test_cutoff_beta_and_anchor_bypass(updates):
    class Fixed:
        def embed(self, texts):
            return np.array([{'anchor':[1.,0.], 'weak':[.1,np.sqrt(.99)], 'zero':[0.,0.]}[t]
                             for t in texts])
    config = IGConfig(beta=2, eta=.05, min_chunk_chars=0, state_roles='assistant_only')
    result = score_dialogue([turn('user','anchor'), turn('assistant','weak')], Fixed(), config)
    assert updates[-1].tolist() == [0] and result.turns[1].information_gain_nats == 0
    result = score_dialogue([turn('assistant','anchor')], Fixed(), replace(config, eta=1))
    assert updates[-1].tolist() == [1 / config.sigma_sq] and result.turns[0].information_gain_nats > 0
    result = score_dialogue([turn('user','zero'), turn('assistant','anchor')], Fixed(), config)
    assert all(t.information_gain_nats == 0 for t in result.turns)


def test_empty_and_lazy_import():
    assert score_dialogue([], HashingEmbedder()).turns == []
    code = 'import promptwork, sys; assert "torch" not in sys.modules; assert "sentence_transformers" not in sys.modules'
    subprocess.run([sys.executable,'-c',code], check=True, timeout=30)


@pytest.mark.parametrize('kwargs', [{'sigma_sq':0}, {'beta':-1}, {'eta':2},
                                    {'state_roles':'bad'}, {'user_relevance':'bad'}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        IGConfig(**kwargs)


def test_user_none_multichunk_and_no_anchor_cutoff(updates):
    turns = [turn('user','Apple orchard sentence. Invoice accounting sentence.'),
             turn('user','Дякую, ок')]
    result = score_dialogue(turns, HashingEmbedder(16), IGConfig(eta=1))
    assert [a.tolist() for a in updates] == [[4.,4.],[4.]]
    assert all(t.information_gain_nats > 0 for t in result.turns)


def test_assistant_anchor_is_latest_user_and_ignores_system(updates):
    turns = [turn('user','apple pear orchard'), turn('user','invoice tax accounting'),
             turn('system','apple pear orchard'), turn('assistant','invoice tax accounting')]
    score_dialogue(turns, HashingEmbedder(16))
    assert updates[-1].tolist() == [4.]


def test_user_only_config():
    assert IGConfig(state_roles='user_only').state_roles == 'user_only'
    assert IGConfig().state_roles == 'both'
    with pytest.raises(ValueError, match='both, assistant_only, or user_only'):
        IGConfig(state_roles='unknown')


def test_user_only_disabled_assistants_do_not_update_state(updates):
    turns = [turn('user','apple pear orchard'),
             turn('assistant','First assistant sentence. Second assistant sentence.'),
             turn('user','invoice tax accounting')]
    result = score_dialogue(turns, HashingEmbedder(32), IGConfig(state_roles='user_only'))
    assert result.turns[1].information_gain_nats == 0 and len(updates) == 2
    assert all(t.information_gain_nats > 0 for t in result.turns if t.role == 'user')
    spy = SpyEmbedder()
    zero = score_dialogue([turn('assistant','Disabled assistant text')], spy,
                          IGConfig(state_roles='user_only'))
    assert [t.information_gain_nats for t in zero.turns] == [0] and spy.calls == []
    assert len(updates) == 2


def test_user_only_equivalent_to_users_without_assistants():
    turns = [turn('user','apple pear orchard'), turn('assistant','apple pear orchard'),
             turn('user','invoice tax accounting'), turn('assistant','some other response'),
             turn('user','apple pear orchard')]
    embedder = HashingEmbedder(32)
    actual = score_dialogue(turns, embedder, IGConfig(state_roles='user_only'))
    expected = score_dialogue([t for t in turns if t['role']=='user'], embedder)
    np.testing.assert_allclose([t.information_gain_nats for t in actual.turns if t.role=='user'],
                               [t.information_gain_nats for t in expected.turns], atol=1e-12, rtol=0)


@pytest.mark.parametrize('relevance', ['none','first_user'])
def test_user_only_independent_of_assistant_text(relevance, updates):
    turns = [turn('user','apple pear orchard'), turn('assistant','apple pear orchard'),
             turn('user','apple pear harvest'), turn('assistant','invoice tax accounting'),
             turn('user','invoice tax accounting')]
    changed = [turn(t['role'], 'Completely different assistant vocabulary.'
                    if t['role']=='assistant' else t['content']) for t in turns]
    config = IGConfig(state_roles='user_only', user_relevance=relevance)
    original = score_dialogue(turns, HashingEmbedder(32), config)
    replacement = score_dialogue(changed, HashingEmbedder(32), config)
    assert [t.information_gain_nats for t in original.turns if t.role=='user'] == [t.information_gain_nats for t in replacement.turns if t.role=='user']
    for a,b in zip(updates[:3], updates[3:]):
        np.testing.assert_array_equal(a,b)


def test_user_only_previous_assistant_anchor_without_state_update(updates):
    assistant_text = 'apple pear orchard. apple pear harvest.'
    turns = [turn('user','apple pear orchard'), turn('assistant',assistant_text),
             turn('user','apple pear harvest.')]
    config = IGConfig(user_relevance='previous_assistant')
    both = score_dialogue(turns, HashingEmbedder(32), config)
    spy = SpyEmbedder()
    users = score_dialogue(turns, spy, replace(config, state_roles='user_only'))
    for a,b in zip([updates[0],updates[2]], updates[3:]):
        np.testing.assert_array_equal(a,b)
    assert both.turns[1].information_gain_nats > 0 and both.turns[2].information_gain_nats < users.turns[2].information_gain_nats
    assert updates[-1][0] > 0
    assert len(spy.calls) == 1 and assistant_text in spy.calls[0]
    assert 'apple pear orchard.' not in spy.calls[0]


def test_user_only_embedding_economy():
    spy = SpyEmbedder()
    score_dialogue([turn('user','apple pear orchard'),
                   turn('assistant','Excluded assistant sentence. Another excluded sentence.'),
                   turn('user','invoice tax accounting')], spy, IGConfig(state_roles='user_only'))
    assert spy.calls == [['apple pear orchard','invoice tax accounting']]


def test_stripped_anchor_deduplication():
    spy = SpyEmbedder()
    score_dialogue([turn('user','Склади звіт.\n'), turn('assistant','Склади звіт.')], spy)
    assert spy.calls == [['Склади звіт.']]


@pytest.mark.parametrize('state_roles', ['both','assistant_only'])
def test_empty_first_user_does_not_anchor_assistant(state_roles, updates):
    result = score_dialogue([turn('user',''), turn('assistant','apple pear orchard')],
                            HashingEmbedder(32), IGConfig(state_roles=state_roles))
    assert result.turns[0].information_gain_nats == 0 and result.turns[1].information_gain_nats > 0
    assert len(updates) == 1 and updates[0].tolist() == [4.]


def test_empty_user_keeps_last_nonempty_anchor(updates):
    spy = SpyEmbedder()
    result = score_dialogue([turn('user','apple pear orchard'), turn('user','   '),
                             turn('assistant','apple pear orchard')], spy)
    assert result.turns[1].information_gain_nats == 0
    assert len(updates) == 2 and updates[-1].tolist() == [4.]
    assert spy.calls == [['apple pear orchard']]


@pytest.mark.parametrize('relevance', ['first_user','previous_assistant'])
def test_empty_turns_do_not_replace_user_relevance_anchors(relevance, updates):
    turns = [turn('user',''), turn('user','apple pear orchard'),
             turn('assistant','apple pear orchard'), turn('assistant',' \n '),
             turn('user','apple pear orchard')]
    result = score_dialogue(turns, HashingEmbedder(32),
                            IGConfig(state_roles='user_only', user_relevance=relevance))
    assert len(updates) == 2 and all(a.tolist() == [4.] for a in updates)
    assert result.turns[1].information_gain_nats > 0 and result.turns[-1].information_gain_nats > 0
