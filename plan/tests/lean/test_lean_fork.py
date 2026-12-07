"""Fork certification on real Lean: a sound plan with one failed leaf forks at that leaf, a plan whose
skeleton leaves the goal open does not, and prefix + a correct continuation compiles."""
import pytest

from plan.fork import ForkConfig, Forker
from plan.tests.lean.common import compile_proof, real_rollout

pytestmark = pytest.mark.lean
THM = "theorem t (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by"
REST = "\n  nlinarith [sq_nonneg (x - 2), sq_nonneg (x + 2), h₀, h₁, p]"
SOUND = "\n  have p : x + 2 > 0 := by norm_num" + REST
GAP = "\n  have a : x ≤ 1 := by nlinarith\n  have b : x ≥ 0 := by positivity\n  exact a"


def test_sound_plan_forks_at_failed_leaf_and_fix_compiles(verifier):
    r = real_rollout(verifier, THM, SOUND)
    assert not r.verify.passed
    reqs = Forker(ForkConfig()).requests([[r]], verifier, 0)
    assert len(reqs) == 1
    prefix = SOUND[:reqs[0].cut]
    assert prefix.endswith("have p : x + 2 > 0 :=")
    assert compile_proof(verifier, THM, prefix + " by linarith" + REST).passed


def test_gap_plan_does_not_fork(verifier):
    r = real_rollout(verifier, THM, GAP)
    assert not r.verify.passed
    assert Forker(ForkConfig()).requests([[r]], verifier, 0) == []
