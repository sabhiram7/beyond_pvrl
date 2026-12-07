"""Checks the textual plan features on small proofs."""
from hard import plan_signals as ps

ST = "theorem t (x y : ℝ) (h : x + y = 2) : x * y ≤ 1 := by"


def test_claims_and_restate():
    proof = "\n  have h1 : x * y ≤ 1 := by\n    nlinarith\n  have h2 : (x - y) ^ 2 ≥ 0 := by positivity\n  exact h1\n"
    cs = [c for _, c in ps.claims(proof)]
    assert cs == ["x * y ≤ 1", "(x - y) ^ 2 ≥ 0"]
    goal = ps.theorem_parts(ST)[1]
    assert ps.restates_goal(cs[0], goal)
    assert not ps.restates_goal(cs[1], goal)


def test_novelty():
    assert ps.novelty("x * y ≤ 1", ST) == 0.0
    assert ps.novelty("Real.sin x = 0", ST) > 0.3


def test_opening_skips_have():
    assert ps.opening("\n  have h : x = 1 := by simp\n  induction n\n  · simp\n") == "induction>simp"


def test_first_error_offset():
    c = "\n  a\n  b\n"
    assert ps.first_error_offset(c, [{"severity": "error", "line": 7}], 4) == c.index("  b")
    assert ps.first_error_offset(c, [{"severity": "warning", "line": 7}], 4) is None
