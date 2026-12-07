"""Code assembly, message positions, edit maps and token placement."""
from plan.code import column_at, default_build_code, line_starts, message_pos, proof_text
from plan.edits import Edit, apply_edits, map_back
from plan.tokens import token_at
from plan.tests.helpers import msg_at

THM = "theorem t (x : ℝ) (h₀ : 0 < x) : x ≥ 0 := by"


def test_proof_text_stops_at_fence():
    assert proof_text("\n  linarith\n```\nmore") == "\n  linarith\n"
    assert proof_text("\n  linarith") == "\n  linarith"


def test_message_position_round_trip_with_unicode():
    proof = "\n  have h : (x:ℝ) ≥ 0 := by\n    positivity\n  linarith [h₀]"
    code, off = default_build_code("import Mathlib\n\n", THM, proof)
    for needle in ("positivity", "linarith [h₀]", "ℝ) ≥"):
        m = msg_at(code, needle)
        assert proof[message_pos(m, line_starts(code), off):].startswith(needle)


def test_prefix_positions_are_negative_and_first_line_column():
    proof = " nlinarith"
    code, off = default_build_code("import Mathlib\n", THM, proof)
    assert message_pos(msg_at(code, "by"), line_starts(code), off) < 0
    assert column_at(code, off) == len(THM)


def test_map_back_through_replacements_and_inserts():
    text = "abc DEF ghi"
    new, segs = apply_edits(text, [Edit(4, 7, "sorry", "s"), Edit(0, 0, "XX\n", "i"), Edit(8, 8, "", "z")])
    assert new == "XX\nabc sorry ghi"
    assert map_back(segs, 0) == (0, "i")
    assert map_back(segs, 3) == (0, None)
    assert map_back(segs, new.index("sorry") + 2) == (4, "s")
    assert map_back(segs, new.index("ghi")) == (8, None)


def test_token_at_handles_shared_and_gap_spans():
    offs = [(0, 3), (3, 5), (3, 5), (7, 9), (9, 9)]
    assert token_at(offs, 4) == 1
    assert token_at(offs, 5) == 3
    assert token_at(offs, 9) is None
