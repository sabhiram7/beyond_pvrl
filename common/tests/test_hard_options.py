"""LR schedules and the filter that drops groups with uniform outcomes."""
import numpy as np

from common.group_filter import informative
from common.lr_schedule import lr_factor
from common.types import Rollout, VerifyResult


def ro(ok):
    r = Rollout("p", "t", "x", "c", token_ids=[1, 2])
    r.verify = VerifyResult(ok)
    return r


def test_linear_matches_old():
    assert lr_factor("linear", 0, 100) == 1.0
    assert lr_factor("linear", 50, 100) == 0.5
    assert lr_factor("linear", 100, 100) == 0.0


def test_constant_tail():
    assert lr_factor("constant_tail", 0, 1000) == 1.0
    assert lr_factor("constant_tail", 900, 1000) == 1.0
    assert 0.45 < lr_factor("constant_tail", 950, 1000) < 0.55
    assert lr_factor("constant_tail", 1000, 1000) < 1e-9
    assert lr_factor("constant_tail", 4, 4) < 1e-9


def test_drop_uniform():
    allfail, allpass, mixed = [ro(False), ro(False)], [ro(True), ro(True)], [ro(True), ro(False)]
    advs = [[np.zeros(2)] * 2, [np.zeros(2)] * 2, [np.ones(2), -np.ones(2)]]
    r, a = informative([allfail, allpass, mixed], advs)
    assert r == mixed and len(a) == 2


def test_uniform_step_keeps_everything():
    allfail = [ro(False), ro(False)]
    r, a = informative([allfail], [[np.zeros(2)] * 2])
    assert len(r) == 2 and len(a) == 2


def test_forks_survive():
    allfail = [ro(False), ro(False)]
    f = [ro(True)]
    r, a = informative([allfail], [[np.zeros(2)] * 2], f, [np.ones(2)])
    assert r == f


def test_forked_parent_of_a_uniform_group_survives():
    allfail = [ro(False), ro(False)]
    f = ro(True)
    f.parent = 1
    r, a = informative([allfail], [[np.zeros(2), np.full(2, 0.5)]], [f], [np.ones(2)])
    assert r == [allfail[1], f] and np.allclose(a[0], 0.5)


def test_drop_zero_keeps_all_fail_groups_with_process_terms():
    allfail, allpass, mixed = [ro(False), ro(False)], [ro(True), ro(True)], [ro(True), ro(False)]
    advs = [[np.array([-0.05, 0.0])] * 2, [np.zeros(2)] * 2, [np.ones(2), -np.ones(2)]]
    r, _ = informative([allfail, allpass, mixed], advs, nonzero=True)
    assert r == allfail + mixed
    r, _ = informative([allfail, allpass, mixed], advs)
    assert r == mixed
