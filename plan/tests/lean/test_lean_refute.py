"""Refuter behaviour on real Lean: false claims must be refuted, true claims never, and an
inconsistent context must not make a true claim look refuted."""
import pytest

from plan.credit import assess_group
from plan.tests.lean.common import config, real_rollout

pytestmark = pytest.mark.lean
THM = "theorem t (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by"
NTHM = "theorem tn (n : ℕ) (h₀ : 0 < n) (h₁ : n ≤ 3) : n ^ 2 ≤ 9 := by"


def _refuted_names(verifier, theorem, proof):
    rep = assess_group([real_rollout(verifier, theorem, proof)], verifier, config())[0]
    tree = rep.analysis.tree
    return {tree.items[i].claim.names[0] for i in rep.verdict.refuted}, rep


TRUE_CLAIMS = [
    (THM, "x ≥ 0"), (THM, "x ≠ 0"), (THM, "x ^ 2 - 4 = 0"), (THM, "x < 3"),
    (NTHM, "n - 1 + 1 = n"), (NTHM, "n / 2 * 2 ≤ n"), (NTHM, "n < 4"), (NTHM, "n ^ 2 ≤ 9"),
]


@pytest.mark.parametrize("theorem,stmt", TRUE_CLAIMS)
def test_true_claims_are_never_refuted(verifier, theorem, stmt):
    proof = f"\n  have c : {stmt} := by\n    sorry\n  sorry"
    names, rep = _refuted_names(verifier, theorem, proof)
    assert names == set(), rep.verdict


@pytest.mark.parametrize("theorem,stmt", [(THM, "x ≤ 1"), (THM, "x ^ 2 = 5"), (NTHM, "n ≥ 4"), (NTHM, "n = 0")])
def test_false_claims_are_refuted(verifier, theorem, stmt):
    names, rep = _refuted_names(verifier, theorem, f"\n  have c : {stmt} := by\n    sorry\n  sorry")
    assert names == {"c"}, rep.verdict


def test_counterexample_search_on_nat(verifier):
    names, rep = _refuted_names(verifier, "theorem u (n : ℕ) (h : n > 0) : n ≥ 1 := by",
                                "\n  have c : n * n ≤ 2 * n := by\n    nlinarith\n  omega")
    assert names == {"c"} and "sc" in next(iter(rep.verdict.refuted.values())), rep.verdict


def test_earlier_false_claim_does_not_poison_later_true_claim(verifier):
    proof = "\n  have bad : x < 0 := by linarith\n  have good : x > 1 := by nlinarith\n  linarith"
    names, rep = _refuted_names(verifier, THM, proof)
    assert "good" not in names and "bad" in names, rep.verdict


def test_inconsistent_hypotheses_refute_nothing(verifier):
    proof = "\n  have c : x = 7 := by\n    sorry\n  sorry"
    names, rep = _refuted_names(verifier, "theorem v (x : ℝ) (h₀ : x > 1) (h₁ : x < 0) : x = 2 := by", proof)
    assert names == set(), rep.verdict
