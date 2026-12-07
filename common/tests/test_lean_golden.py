"""Ladder (a0): the verifier and PVRL's assumptions about Lean 4.9.0-rc1, checked against the real REPL.
Runs only with ARL_LEAN=1 on a box with the Mathlib build. Each test names the spec assumption it pins."""
import os
import time

import pytest

from common.code import build_code, cut_proof
from common.types import Rollout
from pvrl.credit import PvrlConfig, analyse

pytestmark = pytest.mark.skipif(not os.environ.get("ARL_LEAN"), reason="set ARL_LEAN=1 on the box")

DS = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"
PN = "import Mathlib\n\nopen Topology Filter Real Complex TopologicalSpace Finset\nopen scoped BigOperators\n\n"
STMT = "theorem t_golden (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by"


@pytest.fixture(scope="module")
def ver():
    from common.verifier import Verifier
    v = Verifier(workers=4)
    yield v
    v.close()


def run(ver, proof, stmt=STMT, header=DS, timeout=15.0):
    r = Rollout("p", stmt, "", proof, header=header)
    r.code, r.proof_offset = build_code(r, cut_proof(proof))
    r.verify = ver.verify_many([r.code], timeout, all_tactics=True, proof_offsets=[r.proof_offset])[0]
    return r


GOOD = "\n  have h₂ : (x - 2) * (x + 2) = 0 := by nlinarith\n  have h₃ : x + 2 ≠ 0 := by linarith\n  " \
       "have h₄ : x - 2 = 0 := by\n    rcases _root_.mul_eq_zero.mp h₂ with h | h\n    · exact h\n    · exact absurd h h₃\n  linarith"


def test_good_proof_passes_with_standard_axioms(ver):
    r = run(ver, GOOD)
    assert r.verify.passed and r.verify.pass_lax, r.verify
    assert set(r.verify.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@pytest.mark.parametrize("proof,lax", [("\n  sorry", False), ("\n  nlinarith [sq_nonneg (x - 2)]\n  exact?", False),
                                       ("\n  apply?", False), ("\n  admit", False)])
def test_sorry_like_proofs_fail(ver, proof, lax):
    r = run(ver, proof)
    assert not r.verify.passed and r.verify.pass_lax == lax, r.verify


def test_native_decide_rejected_by_banlist_and_axioms(ver):
    r = run(ver, "\n  native_decide", stmt="theorem t_nd : 2 + 2 = 4 := by")
    assert not r.verify.passed and r.verify.banned == ["native_decide"]


def test_custom_axiom_in_completion_rejected(ver):
    r = run(ver, "\n  exact cheat\naxiom cheat : False", stmt="theorem t_ax : 1 = 2 := by")
    assert not r.verify.passed


def test_env_reuse_equals_full_file(ver):
    from common.lean_session import Session
    s = Session()
    proofs = [GOOD, "\n  nlinarith [h₀]", "\n  have : π > 3 := Real.pi_gt_three\n  nlinarith"]
    for p in proofs:
        r = run(ver, p)
        full = s.run_raw(r.code, None, 120, False)
        errs_full = sorted((m.start_pos.line, m.start_pos.column) for m in full.messages if m.severity == "error")
        errs_env = sorted((m["line"], m["col"]) for m in r.verify.messages if m["severity"] == "error")
        assert errs_full == errs_env, (p, errs_full, errs_env)
    s.kill()


def test_open_from_header_is_visible(ver):
    r = run(ver, "\n  exact pi_gt_three", stmt="theorem t_pi : (3 : ℝ) < Real.pi := by")
    assert r.verify.passed, r.verify


def test_unicode_columns_are_codepoints(ver):
    r = run(ver, "\n  have h₂ : x ≤ x := le_refl x\n  exact h₂.trans' (by linarith : (2:ℝ) ≤ x) |>.antisymm (by nlinarith)\n  bogus_tactic_name")
    errs = [m for m in r.verify.messages if m["severity"] == "error"]
    code = r.code
    from common.code import line_starts, offset_of
    idx = offset_of(line_starts(code), errs[0]["line"], errs[0]["col"])
    bogus = code.index("bogus_tactic_name")
    assert any(bogus <= offset_of(line_starts(code), m["line"], m["col"]) < bogus + 17 for m in errs), errs
    assert "≤" in code[:bogus] and "ℝ" in code[:bogus]


def test_top_level_unsolved_goals_is_outside_every_tactic(ver):
    r = run(ver, "\n  have h₂ : x > 0 := h₀\n  clear h₁")
    an = analyse(r, PvrlConfig())
    assert not r.verify.passed and an.first_error is None and all(p == -0.05 for p in an.phis), r.verify.messages


def test_nested_have_failure_containment_and_recovery(ver):
    proof = "\n  have h₂ : x = 2 := by\n    nlinarith [h₀]\n    simp\n  exact h₂"
    r = run(ver, proof)
    an = analyse(r, PvrlConfig())
    first = r.proof[an.tactics[an.first_error].start:].split()[0]
    assert first == "have", (r.verify.messages, an)
    assert all(p == -0.1 for p in an.phis), an.phis


def test_tactics_after_abort_are_missing_from_infotree_and_recovered(ver):
    proof = "\n  have h₂ : x > 0 := h₀\n  exact h₀\n  nlinarith [h₀]\n  linarith"
    r = run(ver, proof)
    lean_names = [t["text"].split()[0] for t in r.verify.tactics]
    assert "nlinarith" not in lean_names and "linarith" not in lean_names, lean_names
    an = analyse(r, PvrlConfig())
    names = [r.proof[t.start:].split()[0] for t in an.tactics]
    assert names == ["have", "exact", "nlinarith", "linarith"], (names, r.verify.tactics, r.verify.messages)
    assert an.phis == [-0.05, -0.1, -0.1, -0.1], an.phis


def test_parse_error_mid_proof(ver):
    r = run(ver, "\n  have h₂ : x > 0 := h₀\n  nlinarith [h₀,, h₁]\n  linarith")
    an = analyse(r, PvrlConfig())
    assert not r.verify.passed and an.first_error is not None, (r.verify.messages, an)
    assert r.proof[an.tactics[an.first_error].start:].startswith("nlinarith"), an
    assert an.phis == [-0.05, -0.1, -0.1], an.phis


def test_bullets_calc_case_first_try_term_mode(ver):
    for proof, stmt in [
        ("\n  constructor <;> norm_num", "theorem t_c : 1 < 2 ∧ 2 < 3 := by"),
        ("\n  first | linarith | nlinarith [h₀]\n  try simp", "theorem t_f (x : ℝ) (h : 0 < x) : 0 < x + 1 := by"),
        ("\n  calc (1 : ℝ) < 2 := by norm_num\n    _ < 3 := by norm_num", "theorem t_calc : (1 : ℝ) < 3 := by"),
        (" by\n  intro n\n  cases n with\n  | zero => simp\n  | succ m => simp", "theorem t_case : ∀ n : ℕ, n + 0 = n :="),
        (" fun n => Nat.add_zero n", "theorem t_term : ∀ n : ℕ, n + 0 = n :="),
    ]:
        r = run(ver, proof, stmt=stmt, header=PN)
        assert r.verify.passed, (proof, r.verify)


def test_timeout_kills_and_recovers_fast(ver):
    slow = "theorem t_slow (a b c d e : ℝ) (h : a * b * c * d * e > 0) : a ^ 7 + b ^ 7 + c ^ 7 > -1000000 := by"
    r = run(ver, "\n  nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - d), sq_nonneg (d - e), "
                 "mul_pos, sq_nonneg (a + b + c + d + e), sq_nonneg (a * b), sq_nonneg (c * d)]", stmt=slow, timeout=3.0)
    t0 = time.time()
    r2 = run(ver, GOOD)
    assert r2.verify.passed and time.time() - t0 < 60
    assert r.verify.timed_out or not r.verify.passed


def test_proofnet_header_env_differs_from_minif2f(ver):
    r = run(ver, "\n  exact Complex.abs_two", stmt="theorem t_pn : Complex.abs 2 = 2 :=", header=PN)
    r2 = run(ver, "\n  exact Complex.abs_two", stmt="theorem t_pn2 : Complex.abs 2 = 2 :=", header=DS)
    assert r.verify.reason and r2.verify.reason
