"""Prompt/header splitting, the banlist and position helpers."""
from common.code import (PREFIX, banned_hits, build_code, cut_proof, line_starts, offset_of, split_header,
                         split_prompt, strip_comments, theorem_name)
from common.data import STP_HEADER, alpha_signature, contamination_keys, is_contaminated, signature
from common.types import Rollout

DS_HEADER = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"
PN_HEADER = "import Mathlib\n\nopen Topology Filter Real Complex TopologicalSpace Finset\nopen scoped BigOperators\n\n"


def test_split_prompt_ds_and_stp_and_proofnet():
    stmt = "theorem t (x : ℝ) (h₀ : 0 < x) : x = x := by\n"
    for header in (DS_HEADER, PN_HEADER, STP_HEADER + "\n"):
        h, s = split_prompt(PREFIX + header + stmt)
        assert (h, s) == (header, stmt)


def test_split_header_keeps_set_option_in_and_open_in_in_body():
    code = "import Mathlib\nopen Real\n\nset_option maxHeartbeats 400000 in\ntheorem t : 1 = 1 := by rfl"
    h, b = split_header(code)
    assert h == "import Mathlib\nopen Real\n\n" and b.startswith("set_option maxHeartbeats 400000 in")
    h, b = split_header("import Mathlib\nopen Nat in\ntheorem t : 1 = 1 := rfl")
    assert b.startswith("open Nat in")


def test_docstring_stays_in_body():
    h, b = split_header("import Mathlib\n\n/-- doc -/\ntheorem t : True := trivial")
    assert b.startswith("/-- doc -/")


def test_cut_and_build_code():
    r = Rollout("p", "theorem t : 1 = 1 := by", "", "\n  rfl\n```\nextra", header=DS_HEADER)
    code, off = build_code(r, cut_proof(r.completion))
    assert code == DS_HEADER + "theorem t : 1 = 1 := by\n  rfl\n" and code[off:] == "\n  rfl\n"


def test_build_code_falls_back_to_prompt_header():
    r = Rollout("p", "theorem t : 1 = 1 := by", PREFIX + PN_HEADER + "theorem t : 1 = 1 := by", "\n  rfl")
    assert build_code(r, r.completion)[0].startswith(PN_HEADER)


def test_banlist_ignores_comments_and_finds_tricks():
    assert banned_hits("\n  -- sorry, not used\n  /- admit -/ simp") == []
    names = [n for n, _ in banned_hits("\n  apply?\n  native_decide\n  sorry")]
    assert names == ["apply?", "native_decide", "sorry"]
    assert [n for n, _ in banned_hits("\n  simp\ntheorem other : True := trivial")] == ["toplevel"]
    assert [n for n, _ in banned_hits("\n  set_option maxHeartbeats 400000 in\n  nlinarith")] == []
    assert {n for n, _ in banned_hits("\n  set_option debug.skipKernelTC true in\n  simp")} == {"debug", "set_option"}


def test_strip_comments_keeps_offsets():
    s = "a -- x\n/- y /- z -/ w -/b"
    out = strip_comments(s)
    assert len(out) == len(s) and out.endswith("b") and "x" not in out and "w" not in out


def test_theorem_name_and_positions():
    assert theorem_name("theorem mathd_algebra_141 (a b : ℝ) : a = a := by") == "mathd_algebra_141"
    assert theorem_name("noncomputable def exercise_1_6_11 {A B : Type*} :") == "exercise_1_6_11"
    code = "ab\nℝ≤x\n"
    st = line_starts(code)
    assert code[offset_of(st, 2, 2)] == "x"


def test_contamination_matches_renamed_variables():
    keys = contamination_keys(["theorem mathd_1 (x : ℝ) (h₀ : 0 < x) : x ^ 2 > 0 := by sorry"])
    assert is_contaminated("theorem other (y : ℝ) (h₁ : 0 < y) : y ^ 2 > 0 := by", keys)
    assert not is_contaminated("theorem other (y : ℝ) (h₁ : 0 < y) : y ^ 3 > 0 := by", keys)
    assert signature("theorem a  (x : ℕ)\n : x = x := by") == "(x : ℕ) : x = x"
    assert alpha_signature("theorem a (x : ℕ) : Real.sqrt x = x := by") == "(v0 : ℕ) : Real.sqrt v0 = v0"
