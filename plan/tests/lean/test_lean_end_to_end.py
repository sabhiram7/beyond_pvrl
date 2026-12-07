"""Whole credit function on real Lean: sign preservation, Lean-call count and wall time per group."""
import time

import numpy as np
import pytest

from plan.credit import compute_token_advantages_with_reports
from plan.tests.lean.common import config, real_rollout

pytestmark = pytest.mark.lean
THM = "theorem t (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by"
PROOFS = [
    "\n  nlinarith [sq_nonneg (x - 2), sq_nonneg (x + 2), h₀, h₁]",
    "\n  have a : x ≤ 1 := by nlinarith\n  have b : x ≥ 0 := by positivity\n  nlinarith [a, b]",
    "\n  have a : (x - 2) * (x + 2) = 0 := by nlinarith\n  have p : x + 2 > 0 := by linarith\n"
    "  have q : x - 2 = 0 := by\n    rcases mul_eq_zero.mp a with h | h\n    · exact h\n    · linarith\n  linarith",
    "\n  have pad : (1 : ℝ) = 1 := rfl\n  nlinarith [h₀]",
]


def test_group_end_to_end(verifier):
    group = [real_rollout(verifier, THM, p) for p in PROOFS]
    t0 = time.time()
    advs, reps = compute_token_advantages_with_reports(group, verifier, config())
    dt = time.time() - t0
    for r, a in zip(group, advs):
        assert np.all(a >= -1e-9) if r.verify.passed else np.all(a <= 1e-9)
    calls = sum(rep.verdict.lean_calls for rep in reps if rep.verdict)
    print(f"extra Lean calls {calls}, wall {dt:.1f}s, passed {[r.verify.passed for r in group]}")
    print([(rep.verdict.refuted, rep.verdict.sufficient) for rep in reps if rep.verdict])
