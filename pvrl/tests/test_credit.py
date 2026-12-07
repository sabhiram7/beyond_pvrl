"""PVRL credit on hand-built Lean outputs: first-error propagation under span containment and the
partition flag, the un-elaborated tail, passes, timeouts, banned constructs and the group numbers.
Lean's real behaviour on these shapes is checked separately on the box (common/tests/test_lean_golden.py)."""
import numpy as np

from common.tests.fake_lean import msg, rollout, tac
from pvrl.credit import PvrlConfig, analyse, annotate, compute_with_info

D1, D2 = -0.05, -0.1
STMT = "theorem imo_1960_p2 (x : ℝ) (h₀ : 0 ≤ 1 + 2 * x) : -(1 / 2) ≤ x ∧ x < 45 / 8 := by"

TABLE9 = """
  have h_3 : 0 < (1 - Real.sqrt (1 + 2 * x)) ^ 2 := by positivity
  have h_5 : 0 ≤ 1 + 2 * x := by linarith
  have h_8 : -(1 / 2) ≤ x := by
    rw [div_lt_iff h_3] at h₀
    nlinarith
  have h_9 : x < 45 / 8 := by
    nlinarith
  exact ⟨h_8, h_9⟩"""


def table9(passed=False):
    r = rollout(STMT, TABLE9, passed)
    c = r.code
    have8_span = c[c.index("have h_8"):c.index("have h_9")].rstrip()
    r.verify.tactics = [tac(c, "have h_3", span=c[c.index("have h_3"):c.index("\n", c.index("have h_3"))]),
                        tac(c, "positivity"),
                        tac(c, "have h_5", span="have h_5 : 0 ≤ 1 + 2 * x := by linarith"), tac(c, "linarith"),
                        tac(c, "have h_8", span=have8_span), tac(c, "rw [div_lt_iff h_3] at h₀"),
                        tac(c, "nlinarith"),
                        tac(c, "have h_9", span="have h_9 : x < 45 / 8 := by\n    nlinarith"),
                        tac(c, "nlinarith", nth=1), tac(c, "exact ⟨h_8, h_9⟩")]
    r.verify.messages = [] if passed else [msg(c, "nlinarith", "linarith failed to find a contradiction")]
    return r


def phis_by_text(r, an):
    return [(r.proof[t.start:t.start + 8], p) for t, p in zip(an.tactics, an.phis)]


def test_containment_marks_enclosing_have_as_first_error():
    r = table9()
    an = analyse(r, PvrlConfig())
    got = phis_by_text(r, an)
    assert [p for _, p in got] == [D1, D1, D1, D1, D2, D2, D2, D2, D2, D2]
    assert got[4][0].startswith("have h_8")


def test_partition_flag_marks_the_leaf():
    r = table9()
    an = analyse(r, PvrlConfig(attrib="partition"))
    assert [p for _, p in phis_by_text(r, an)] == [D1] * 6 + [D2] * 4


def test_no_first_error_only_erroring_tactics():
    r = table9()
    an = analyse(r, PvrlConfig(first_error=False))
    assert [p for _, p in phis_by_text(r, an)] == [D1] * 4 + [D2, D1, D2, D1, D1, D1]


def test_top_level_unsolved_goals_at_statement_gives_all_d1():
    r = rollout(STMT, "\n  intro y\n  simp")
    c = r.code
    r.verify.tactics = [tac(c, "intro y"), tac(c, "simp")]
    r.verify.messages = [msg(c, "by", "unsolved goals\n⊢ False", after=c.index(":= by"))]
    an = analyse(r, PvrlConfig())
    assert an.first_error is None and an.phis == [D1, D1] and not an.unattributable


def test_tail_tactics_after_abort_get_d2():
    proof = "\n  intro y\n  linarith\n  simp [h₀] at *\n  constructor <;> nlinarith [sq_nonneg (x - 1),\n    sq_nonneg x]\n  ring"
    r = rollout(STMT, proof)
    c = r.code
    r.verify.tactics = [tac(c, "intro y"), tac(c, "linarith")]
    r.verify.messages = [msg(c, "linarith")]
    an = analyse(r, PvrlConfig())
    starts = [r.proof[t.start:].split()[0] for t in an.tactics]
    assert starts == ["intro", "linarith", "simp", "constructor", "nlinarith", "ring"]
    assert an.phis == [D1] + [D2] * 5
    assert [t.source for t in an.tactics] == ["lean", "lean", "text", "text", "text", "text"]


def test_dedupe_of_repeated_infotree_nodes():
    r = rollout(STMT, "\n  constructor <;> linarith")
    c = r.code
    r.verify.tactics = [tac(c, "constructor"), tac(c, "linarith"), tac(c, "linarith")]
    r.verify.passed = True
    an = analyse(r, PvrlConfig())
    assert len(an.tactics) == 2 and an.phis == [1.0, 1.0]


def test_banned_tactic_is_a_pseudo_error():
    r = rollout(STMT, "\n  intro y\n  native_decide")
    c = r.code
    r.verify.tactics = [tac(c, "intro y"), tac(c, "native_decide")]
    r.verify.pass_lax, r.verify.banned = True, ["native_decide"]
    an = analyse(r, PvrlConfig())
    assert an.phis == [D1, D2]


def test_group_numbers_and_first_token_placement():
    rs = [table9(passed=True), table9(), table9(), table9()]
    advs, infos = compute_with_info(rs)
    for k, (r, a) in enumerate(zip(rs, advs)):
        base = a[-1]
        bumps = {i: round(v - base, 4) for i, v in enumerate(a) if abs(v - base) > 1e-6}
        firsts = [r.token_offsets and next(i for i, (s, e) in enumerate(r.token_offsets) if s <= t.start < e)
                  for t in infos[k]["analysis"].tactics]
        assert sorted(bumps) == sorted(firsts)
        if k == 0:
            assert set(bumps.values()) == {0.75}
        else:
            assert set(bumps.values()) == {round(D1 - 0.25, 4), round(D2 - 0.25, 4)}
    assert np.allclose([a[-1] for a in advs], [1.5, -0.5, -0.5, -0.5], atol=1e-3)


def test_all_fail_group_has_process_term_only():
    rs = [table9() for _ in range(4)]
    advs, _ = compute_with_info(rs)
    vals = set(np.round(advs[0], 4))
    assert vals == {0.0, D1, D2}


def test_all_pass_group_is_zero():
    rs = [table9(passed=True) for _ in range(4)]
    advs, _ = compute_with_info(rs)
    assert all(np.allclose(a, 0) for a in advs)


def test_timeout_has_outcome_only():
    rs = [table9(passed=True), table9(), table9(), table9()]
    rs[1].verify.timed_out = True
    advs, _ = compute_with_info(rs)
    assert np.allclose(advs[1], -0.5, atol=1e-3)


def test_tactic_only_and_annotate():
    rs = [table9(passed=True), table9(), table9(), table9()]
    advs, _ = compute_with_info(rs, cfg=PvrlConfig(use_outcome=False))
    assert np.count_nonzero(advs[0]) == 10
    text = annotate(rs[1], advs[1], 0.0)
    assert "⟦-0.300⟧" in text and "⟦-0.350⟧" in text


def test_parse_error_at_eof_of_truncated_proof_is_attributed():
    r = rollout(STMT, "\n  intro y\n  nlinarith [sq_nonneg (x - 1),")
    c = r.code
    r.verify.tactics = [tac(c, "intro y")]
    eof = len(c)
    line, col = c.count("\n", 0, eof) + 1, eof - (c.rfind("\n", 0, eof) + 1)
    r.verify.messages = [{"severity": "error", "line": line, "col": col, "end_line": None, "end_col": None,
                          "text": "unexpected end of input"}]
    an = analyse(r, PvrlConfig())
    assert an.phis == [D1, D2] and not an.unattributable


def test_bare_by_line_is_not_a_tactic():
    r = rollout("theorem t_pn : 1 = 1 :=", " by\n  simp\n  rfl")
    c = r.code
    r.verify.tactics = [tac(c, "simp")]
    r.verify.messages = [msg(c, "simp", "simp made no progress"), msg(c, "by", "unsolved goals", after=r.proof_offset)]
    an = analyse(r, PvrlConfig())
    starts = [r.proof[t.start:].split()[0] for t in an.tactics]
    assert "by" not in starts and starts == ["simp", "rfl"] and an.phis == [D2, D2]
