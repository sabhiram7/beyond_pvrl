"""The trainer's fork phase with a fake sampler, verifier and forker: prompts are the parent's prompt plus
its own prefix tokens, budgets shrink by the prefix, forks carry the prefix as given tokens, and the
returned advantages line up one-to-one with the fork rollouts."""
import numpy as np

from common.fork_phase import fork_phase
from common.train_config import TrainConfig
from common.types import Rollout, VerifyResult
from plan.fork import ForkConfig, ForkRequest


def tb(tid):
    return bytes([tid])


class Sample:
    def __init__(self, ids):
        self.token_ids, self.logprobs, self.finish_reason = ids, [-0.1] * len(ids), "stop"


class FakeSampler:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, n, temperature, top_p, max_tokens, seeds, adapter):
        self.calls.append((prompts, n, max_tokens, seeds))
        return [[Sample([ord(c) for c in f" done{k}\n```"]) for k in range(n)] for _ in prompts]


class FakeForker:
    cfg = ForkConfig(m=3)

    def requests(self, groups, verifier, step):
        return [ForkRequest(0, 1, 4, 4)]

    def advantages(self, group, advs, forks, credit=None):
        return [a + 1.0 for a in advs], {k: [np.full(len(f.token_ids), 0.5) for f in fs] for k, fs in forks.items()}


def mk(text, passed):
    ids = [ord(c) for c in text]
    return Rollout("p", "theorem t : True := by", "", text, ids, [(i, i + 1) for i in range(len(ids))],
                   VerifyResult(passed), prompt_token_ids=[1, 2, 3], sample_logprobs=[-0.2] * len(ids))


def verify(verifier, rs, cfg):
    for r in rs:
        r.verify = VerifyResult("done1" in r.completion)


def test_fork_phase_builds_forks_from_parent_prefix():
    groups = [[mk("\n  trivial", True), mk("\n  simp\n  exact foo", False)]]
    advs = [[np.zeros(len(r.token_ids)) for r in groups[0]]]
    s = FakeSampler()
    cfg = TrainConfig(run_dir="/tmp/x")
    out, forks, fa, m = fork_phase(FakeForker(), groups, advs, s, None, tb, None, verify, cfg, 7, lambda *a: 11)
    prompts, n, budgets, seeds = s.calls[0]
    assert prompts == [[1, 2, 3] + groups[0][1].token_ids[:4]] and n == 3 and budgets == [cfg.max_tokens - 4]
    assert len(forks) == 3 == len(fa) and all(f.given_tokens == 4 and f.parent == 1 for f in forks)
    assert forks[0].completion.startswith("\n  s") and forks[0].completion.endswith("```")
    assert forks[0].prompt_token_ids == [1, 2, 3]
    assert len(forks[0].sample_logprobs) == len(forks[0].token_ids)
    assert all(len(a) == len(f.token_ids) for a, f in zip(fa, forks))
    assert [f.verify.passed for f in forks] == [False, True, False]
    assert m["fork_rescue"] == 1.0 and m["fork_rollouts"] == 3 and np.allclose(out[0][0], 1.0)
    assert forks[1].code.endswith("\n  s done1\n")


def test_no_requests_no_sampling():
    class None_(FakeForker):
        def requests(self, groups, verifier, step):
            return []
    s = FakeSampler()
    groups = [[mk("\n  trivial", True)]]
    advs = [[np.zeros(9)]]
    out, forks, fa, m = fork_phase(None_(), groups, advs, s, None, tb, None, verify, TrainConfig(run_dir="/x"), 0,
                                   lambda *a: 0)
    assert s.calls == [] and forks == [] and fa == [] and out[0][0] is advs[0][0]
