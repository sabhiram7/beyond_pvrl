"""Fork at the certified leaf with a scripted verifier: which rollouts fork and where, the token cut,
the two-level advantages, and that forks-off leaves the base path untouched."""
import numpy as np
import pytest

from common.types import Rollout as CRollout
from common.types import VerifyResult as CVerify
from plan.fork import ForkConfig, Forker, token_cut
from plan.tests.helpers import ScriptedVerifier, code_of, THM, msg_at, rollout

PROOF = """
  have h2 : x ≥ 1 := by
    nlinarith [h₀]
  have h3 : x ≤ 3 := by nlinarith
  nlinarith [h2, h3]
```"""


def failed(proof=PROOF, needle="nlinarith [h₀]"):
    return rollout(proof, [msg_at(code_of(THM, proof), needle)])


def passed():
    return rollout("\n  nlinarith [h₀, h₁]\n```", [], passed=True)


def lean(sufficient=True):
    return ScriptedVerifier(lambda code: [] if sufficient else [msg_at(code, "nlinarith [h2, h3]")])


def test_token_cut():
    offs = [(0, 3), (3, 6), (6, 6), (6, 9)]
    assert token_cut(offs, 0) == 0
    assert token_cut(offs, 5) == 1
    assert token_cut(offs, 6) == 3
    assert token_cut(offs, 100) == 4


def test_certified_failure_forks_at_first_unproved_claim():
    group = [failed(), passed()]
    reqs = Forker(ForkConfig()).requests([group], lean(True), step=0)
    assert len(reqs) == 1 and reqs[0].parent == 0
    proof = group[0].completion.split("```")[0]
    assert proof[:reqs[0].cut].endswith("have h2 : x ≥ 1 :=")
    end = group[0].token_offsets[reqs[0].n_tokens - 1][1]
    assert end <= reqs[0].cut and group[0].token_offsets[reqs[0].n_tokens][1] > reqs[0].cut


def test_insufficient_skeleton_and_passed_rollouts_do_not_fork():
    assert Forker(ForkConfig()).requests([[failed(), passed()]], lean(False), step=0) == []
    assert Forker(ForkConfig()).requests([[passed(), passed()]], lean(True), step=0) == []


def test_one_parent_per_group_and_certify_cap():
    v = lean(True)
    reqs = Forker(ForkConfig(max_certify=2)).requests([[failed(), failed(), failed()]], v, step=0)
    assert len(reqs) == 1 and len(v.calls) == 2


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        Forker(ForkConfig(mode="other"))


def fork_rollouts(n, passes):
    return [CRollout("p", "", "", "x" * (n + 3), list(range(n + 3)), given_tokens=n,
                     verify=CVerify(bool(p))) for p in passes]


def test_advantages_all_fail_group_gets_signal():
    group = [failed(), failed()]
    base = [np.zeros(len(r.token_ids)) for r in group]
    forks = {0: fork_rollouts(4, [1, 0, 0, 0])}
    advs, fa = Forker(ForkConfig(w=1.0)).advantages(group, base, forks)
    assert np.allclose(advs[0][:4], 0.25) and np.allclose(advs[0][4:], 0.0)
    assert np.allclose(advs[1], 0.0) and np.allclose(base[0], 0.0)
    assert all(np.allclose(a[:4], 0.0) for a in fa[0])
    assert fa[0][0][4] > 0 and all(a[4] < 0 for a in fa[0][1:])


def test_sibling_credit_replaces_outcome_and_prefix_is_zeroed():
    group = [failed(), failed()]
    base = [np.zeros(len(r.token_ids)) for r in group]
    forks = {0: fork_rollouts(4, [1, 0, 0, 0])}
    _, plain = Forker(ForkConfig()).advantages(group, base, forks)
    seen = []
    credit = lambda fs: seen.append(fs) or [np.arange(len(f.token_ids), dtype=float) - 2 for f in fs]
    advs, fa = Forker(ForkConfig()).advantages(group, base, forks, credit)
    assert seen == [forks[0]] and np.allclose(advs[0][:4], 0.25)
    assert all(np.allclose(a[:4], 0.0) and np.allclose(a[4:], np.arange(4, 7) - 2) for a in fa[0])
    from common.advantages import outcome_only
    _, same = Forker(ForkConfig()).advantages(group, base, forks, lambda fs: outcome_only(fs))
    assert all(np.allclose(a, b) for a, b in zip(same[0], plain[0]))


def test_prefix_value_modes():
    group = [failed(), passed()]
    base = [np.zeros(len(r.token_ids)) for r in group]
    forks = {0: fork_rollouts(4, [0, 0, 0, 0])}
    pos, _ = Forker(ForkConfig(prefix_value="pos")).advantages(group, base, forks)
    sym, _ = Forker(ForkConfig(prefix_value="sym")).advantages(group, base, forks)
    off, fa = Forker(ForkConfig(prefix_value="off")).advantages(group, base, forks)
    assert np.allclose(pos[0], 0.0) and np.allclose(off[0], 0.0)
    assert np.allclose(sym[0][:4], -0.5) and np.allclose(sym[0][4:], 0.0)
    assert all(np.allclose(a, 0.0) for a in fa[0])


def test_mask_given_is_noop_without_forks():
    torch = pytest.importorskip("torch")
    from common.train_step import mask_given
    mask = torch.ones(3, 5)
    before = mask.clone()
    rs = [CRollout("p", "", "", "") for _ in range(3)]
    mask_given(mask, rs)
    assert torch.equal(mask, before)
    rs[1].given_tokens = 2
    mask_given(mask, rs)
    assert mask[1, :2].sum() == 0 and mask[1, 2:].sum() == 3 and mask[0].sum() == 5


def test_forks_off_for_pvrl():
    import json
    from common.train_config import TrainConfig
    assert TrainConfig.load("common/configs/pvrl.json").fork == {}
    assert json.loads(TrainConfig.load("common/configs/final_tree_fork.json").to_json())["fork"]["m"] == 4
