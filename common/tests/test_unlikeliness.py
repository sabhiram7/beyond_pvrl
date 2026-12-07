"""Unlikeliness reward: free rollouts are ranked by mean token log-probability, the least likely correct proof keeps
full reward and likelier ones lose up to beta; hinted rollouts and failures are untouched; beta 0 is plain GRPO;
groups uniform before the perturbation are still dropped by the uniform-group filter."""
import numpy as np

from common.advantages import factory, outcome_only, rewards
from common.group_filter import informative
from common.types import Rollout, VerifyResult
from common.unlikeliness import ranks, unlikely_rewards


def ro(passed, lp, opener="", forced=0, n=4):
    return Rollout("p", "t", "P", "c", token_ids=list(range(n)), sample_logprobs=[0.0] * forced + [lp] * (n - forced),
                   verify=VerifyResult(passed), opener=opener, forced_tokens=forced)


def test_ranks_ascending_and_stable():
    assert list(ranks([-0.5, -2.0, -1.0])) == [2, 0, 1]
    assert list(ranks([-1.0, -1.0])) == [0, 1]


def test_free_only_formula():
    g = [ro(True, -0.1), ro(True, -3.0), ro(False, -2.0), ro(True, -1.0), ro(True, -0.01, opener="h", forced=2)]
    r = unlikely_rewards(g, rewards(g), 0.25)
    assert np.allclose(r, [1 - 0.25 * 3 / 4, 1.0, 0.0, 1 - 0.25 * 2 / 4, 1.0])


def test_hint_tokens_do_not_count():
    g = [ro(True, -1.0, opener="h", forced=3), ro(True, -0.5), ro(True, -2.0)]
    assert unlikely_rewards(g, rewards(g), 0.25)[0] == 1.0


def test_twelve_free_four_hinted():
    rng = np.random.default_rng(0)
    g = [ro(bool(rng.integers(2)), float(-rng.random())) for _ in range(12)] + \
        [ro(True, -5.0, opener="h", forced=1) for _ in range(4)]
    r = unlikely_rewards(g, rewards(g), 0.25)
    assert np.all(r[12:] == 1.0)
    lps = [x.sample_logprobs[0] for x in g[:12]]
    order = np.argsort(lps)
    assert np.allclose(r[:12][order], rewards(g)[:12][order] * (1 - 0.25 * np.arange(12) / 12))


def test_off_is_plain_grpo():
    assert factory() is outcome_only
    g = [ro(True, -0.1), ro(False, -3.0), ro(True, -1.0)]
    assert np.allclose(unlikely_rewards(g, rewards(g), 0.0), rewards(g))


def test_credit_prefers_unlikely_success():
    g = [ro(True, -0.1), ro(True, -3.0), ro(False, -1.0), ro(False, -2.0)]
    a = factory(unlikeliness=0.25)(g)
    assert a[1][0] > a[0][0] > 0 > a[2][0]
    assert all(len(x) == 4 for x in a)


def test_uniform_group_still_dropped():
    g1 = [ro(True, -0.1), ro(True, -2.0)]
    g2 = [ro(True, -0.1), ro(False, -2.0)]
    credit = factory(unlikeliness=0.25)
    keep, _ = informative([g1, g2], [credit(g1), credit(g2)])
    assert keep == g2
