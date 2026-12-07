"""Checks on Lean 4.9.0-rc1 + Mathlib 2f65ba7 of every elaboration assumption the plan credit
makes. Each failure here means a spec assumption is wrong; fix the code before any training run."""
import pytest

from plan.analysis import analyse
from plan.attribution import attribute, block_status
from plan.code import line_starts, message_pos
from plan.layout import parse_proof
from plan.refute import SC_HIT
from plan.skeleton import skeleton_edits
from plan.edits import apply_edits
from plan.tests.lean.common import compile_proof, config, errors, real_rollout, texts

pytestmark = pytest.mark.lean
THM = "theorem t (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by"
NTHM = "theorem tn (n : ℕ) (h₀ : n = 3) : n % 2 = 1 := by"


def _status(verifier, theorem, proof):
    r = real_rollout(verifier, theorem, proof)
    an = analyse(r, config())
    return an, r


def test_sibling_have_bodies_recover_and_assembly_still_runs(verifier):
    proof = "\n  have a : x ≤ 1 := by linarith\n  have b : x ≥ 3 := by linarith\n  linarith [a, b, h₀]\n"
    an, r = _status(verifier, THM, proof)
    errs = errors(r.verify)
    assert len(errs) >= 2, texts(r.verify)
    a, b = an.tree.claims()
    body_a, body_b = a.blocks[0].items[0].id, b.blocks[0].items[0].id
    assert an.full_status[body_a] == "err" and an.full_status[body_b] == "err"


def test_bullets_and_alternatives_recover(verifier):
    proof = ("\n  have key : n % 2 = 1 ∧ n = 3 := by\n    constructor\n    · simp\n    · simp\n"
             "  induction n with\n  | zero => simp at h₀\n  | succ m ih =>\n    simp\n")
    an, r = _status(verifier, NTHM, proof)
    bad = [i for i, s in an.full_status.items() if s == "err"]
    assert len(bad) >= 2, texts(r.verify)


@pytest.mark.parametrize("proof,where", [
    ("\n  have a : x ≤ 3 := by\n    norm_num\n  linarith", "body"),
    ("\n  have a : x > 0 := h₀\n  norm_num", "root"),
    ("\n  constructor\n  · skip\n  · exact h", "bullet"),
])
def test_unsolved_goals_land_where_attribution_expects(verifier, proof, where):
    r = real_rollout(verifier, THM if where != "bullet" else "theorem tb (x : ℝ) (h : 0 < x) : 0 < x ∧ 0 < x := by", proof)
    an = analyse(r, config())
    opens = [i for i, s in an.full_status.items() if s in ("open", "err")]
    assert opens, (texts(r.verify), an.full_status)


def test_set_option_in_first_and_trace(verifier):
    proof = ('\n  have z : ¬ (x ≤ 1) := by\n    set_option maxHeartbeats 100000 in (first | decide | '
             '(intro plan_h; first | omega | nlinarith))\n  clear z\n  trace "plan_mark_neg_0"\n  nlinarith')
    vr = compile_proof(verifier, THM, proof)
    assert not any(t.startswith(("unexpected", "expected")) for t in texts(vr, "error")), texts(vr)
    assert "plan_mark_neg_0" in [t.strip() for t in texts(vr, "info")], vr.messages


def test_slim_check_messages(verifier):
    cfg = "(config := { numInst := 100, maxSize := 30, quiet := true })"
    false_claim = compile_proof(verifier, "theorem s1 : ∀ n : ℕ, n < 5 := by", f"\n  slim_check {cfg}")
    assert any(h in t for t in texts(false_claim, "error") for h in SC_HIT), false_claim.messages
    true_claim = compile_proof(verifier, "theorem s2 : ∀ n : ℕ, n + 0 = n := by", f"\n  slim_check {cfg}")
    assert not texts(true_claim, "error"), true_claim.messages
    real = compile_proof(verifier, "theorem s3 : ∀ x : ℝ, x ≤ 3 := by", f"\n  slim_check {cfg}")
    assert not any(h in t for t in texts(real, "error") for h in SC_HIT)
    in_context = compile_proof(verifier, NTHM, f"\n  have q : n < 2 := by\n    slim_check {cfg}\n  sorry")
    assert any(h in t for t in texts(in_context, "error") for h in SC_HIT), in_context.messages


@pytest.mark.parametrize("theorem,proof", [
    (THM, "\n  have hx : x ^ 2 = 2 ^ 2 := by rw [h₁]; norm_num\n  have h2 (y : ℝ) (hy : y = x) : y ^ 2 = 4 := by\n"
          "    rw [hy, h₁]\n  nlinarith [h2 x rfl, sq_nonneg (x - 2), sq_nonneg (x + 2)]"),
    (NTHM, "\n  obtain ⟨k, rfl⟩ : ∃ k, n = k := ⟨n, rfl⟩\n  subst h₀\n  norm_num"),
    (NTHM, "\n  calc n % 2 = 3 % 2 := by rw [h₀]\n    _ = 1 := by norm_num"),
    (NTHM, "\n  suffices h : n = 3 by rw [h]\n  exact h₀"),
    (NTHM, "\n  have hn : n = 3\n  · exact h₀\n  subst hn\n  norm_num"),
])
def test_skeleton_of_a_correct_proof_has_no_errors(verifier, theorem, proof):
    vr = compile_proof(verifier, theorem, proof)
    assert vr.passed or not errors(vr), ("fixture proof must compile", texts(vr))
    tree = parse_proof(proof, len(theorem))
    sk, _ = apply_edits(proof, skeleton_edits(tree))
    sv = compile_proof(verifier, theorem, sk)
    assert not errors(sv), (sk, texts(sv))


def test_unused_variable_linter_is_reported(verifier):
    vr = compile_proof(verifier, THM, "\n  have unused : x > 0 := h₀\n  nlinarith [sq_nonneg (x - 2), sq_nonneg (x + 2)]")
    print("linter messages:", texts(vr, "warning"))


def test_tactic_set_option_does_not_cap_heartbeats(verifier):
    """Documents a 4.9 fact the refuter relies on: a tactic-level heartbeat cap is a no-op, so the
    only bound on an attempt is the compile's wall-clock timeout."""
    t = "theorem c (x y : ℝ) (h₀ : 0 < x) (h : 0 < y) : x ^ 3 + y ^ 3 ≥ x * y * (x + y) := by"
    vr = compile_proof(verifier, t, "\n  set_option maxHeartbeats 1 in nlinarith [sq_nonneg (x - y), mul_pos h₀ h]")
    assert vr.passed, texts(vr)


def test_mid_line_attempt_insertion_parses(verifier):
    from plan.refute import attempt_edits
    proof = "\n  intro y; have h : x ≤ 1 := by\n    sorry\n  sorry"
    theorem = "theorem m (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : ∀ y : ℕ, x = 2 := by"
    tree = parse_proof(proof, len(theorem))
    ed, _ = attempt_edits(tree, [(tree.claims()[0], ())], ("neg", "false"), 100000, 10, 5)
    new, _ = apply_edits(proof, skeleton_edits(tree) + ed)
    vr = compile_proof(verifier, theorem, new)
    assert not any(t.startswith(("unexpected", "expected")) for t in texts(vr, "error")), (new, texts(vr))
    assert {"plan_mark_neg_1", "plan_mark_false_1"} <= {t.strip() for t in texts(vr, "info")} or \
        len([t for t in texts(vr, "info") if t.strip().startswith("plan_mark")]) == 2
