"""Formula checks against numbers from the papers."""
import numpy as np

from pwmeter import metrics as M


def test_entropy_uniform():
    assert abs(M.entropy([0.25] * 4) - 2.0) < 1e-9


def test_evince_counterexample():
    # EVINCE v5: T = P_A = (0.9, 0.1), P_B = (0.5, 0.5), mix = (0.7, 0.3) -> KL = 0.168 bits
    assert abs(M.kl([0.9, 0.1], [0.7, 0.3]) - 0.168) < 1e-3


def test_uig_equals_kl_drop_for_one_hot():
    before, after, z = [0.2, 0.5, 0.3], [0.6, 0.3, 0.1], 0
    one_hot = [1.0, 0.0, 0.0]
    assert abs(M.uig(before, after, z) - (M.kl(one_hot, before) - M.kl(one_hot, after))) < 1e-6


def test_delta_acc_identity():
    init = [True] * 6 + [False] * 4
    final = [True] * 5 + [False] + [True] * 2 + [False] * 2
    d = M.delta_acc(init, final)
    assert abs(d["final_acc_identity"] - d["final_acc_observed"]) < 1e-9


def test_repair_corruption_and_ties():
    assert M.outcome([0.2, 0.8], [0.9, 0.1], 0) == "repair"
    assert M.outcome([0.9, 0.1], [0.2, 0.8], 0) == "corruption"
    assert M.outcome([0.5, 0.5], [0.9, 0.1], 0) == "decided_correct"  # tie is not "wrong"


def test_twr_repetition():
    t = M.token_waste_ratio("the deadline is on friday", ["the deadline is on friday"])
    assert t["repeat_ratio"] == 1.0


def test_wasserstein_ordinal():
    assert abs(M.wasserstein_ordinal([1, 0, 0], [0, 0, 1]) - 2.0) < 1e-6
