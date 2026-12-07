"""Skeleton, removal and refutation-attempt builders (text only, no Lean)."""
from plan.edits import apply_edits
from plan.layout import parse_proof
from plan.refute import attempt_edits, read_attempts, Attempt
from plan.skeleton import removal_edits, skeleton_edits

P = """
  have h1 : x ≤ 1 := by
    nlinarith [h₀]
  have h2 (n : ℕ) : x ≥ n := by nlinarith
  have hx : x > 0
  · linarith
  calc x = x := by rfl
    _ ≤ y := by linarith
  intro z; have h9 : z = z := rfl
  nlinarith [h1, h2]
"""


def test_skeleton_sorries_every_graded_claim_and_nothing_else():
    t = parse_proof(P)
    sk, _ = apply_edits(P, skeleton_edits(t))
    assert "have h1 : x ≤ 1 := sorry\n" in sk
    assert "have h2 (n : ℕ) : x ≥ n := sorry\n" in sk
    assert "have hx : x > 0 := sorry\n" in sk and "· linarith" not in sk
    assert "calc x = x := sorry\n    _ ≤ y := sorry\n" in sk
    assert "have h9 : z = z := sorry" in sk
    assert sk.rstrip().endswith("nlinarith [h1, h2]")
    assert parse_proof(sk).anomalies == []


def test_removal_deletes_the_claim_and_keeps_layout():
    t = parse_proof(P)
    h1 = t.claims()[0]
    new, _ = apply_edits(P, removal_edits(t, h1.id))
    assert "h1 : x ≤ 1" not in new and "have h2 (n : ℕ) : x ≥ n := sorry" in new
    assert parse_proof(new).anomalies == []
    calc_step = [c for c in t.claims() if c.claim.kind == "calc_step"][0]
    assert removal_edits(t, calc_step.id) is None


def test_attempts_are_inserted_before_the_claim_with_binders_and_clears():
    t = parse_proof(P)
    cl = {it.claim.names[0] if it.claim.names else f"s{it.id}": it for it in t.claims()}
    plans = [(cl["h2"], ("h1",)), (cl["h9"], ()), (cl["s" + str(t.claims()[4].id)], ())]
    edits, atts = attempt_edits(t, plans, ("neg", "false"), 1000, 10, 5)
    new, _ = apply_edits(P, skeleton_edits(t) + edits)
    assert "have plan_neg_{} : ¬ (∀ (n : ℕ), x ≥ n) := by\n    try clear h1".format(cl["h2"].id) in new
    assert new.index("plan_false_{}".format(cl["h2"].id)) < new.index("have h2")
    assert "intro z; have plan_neg_" in new
    assert "¬ (x ≤ y)" in new
    pt = parse_proof(new)
    assert pt.anomalies == []
    assert len(atts) == 6


def test_read_attempts_requires_marker_and_no_error():
    atts = [Attempt("neg", 3, "neg:3"), Attempt("false", 3, "false:3"), Attempt("sc", 4, "sc:4"),
            Attempt("neg", 5, "neg:5")]
    markers = {"plan_mark_neg_3", "plan_mark_false_3", "plan_mark_sc_4"}
    errs = {"false:3": ["linarith failed"], "sc:4": ["===\nFound problems!\nx := 3"]}
    out = read_attempts(atts, errs, markers)
    assert out == {("neg", 3): "proved", ("false", 3): "failed", ("sc", 4): "proved", ("neg", 5): "unreached"}
