"""Tree-PVRL on hand-built Lean outputs: equal to PVRL (phis and group advantages) on every proof without
nested blocks, and on nested proofs d2 only where Lean skipped work because of an error."""
import numpy as np
import pytest

from common.tests.fake_lean import msg, rollout, tac
from plan.code import column_at
from plan.layout import parse_proof
from pvrl.credit import PvrlConfig, analyse, compute_with_info
from pvrl.tests.test_credit import STMT, table9
from pvrl.tree_credit import analyse as tree_analyse

D1, D2 = -0.05, -0.1

FLAT = ["intro y", "norm_num at h₀", "constructor <;> nlinarith [sq_nonneg (x - 1)]", "simp only [abs_lt] at *",
        "positivity"]


def flat_rollout(fail_at: int, ran_all: bool, needle: str | None = None):
    r = rollout(STMT, "".join("\n  " + t for t in FLAT))
    c = r.code
    pieces = ["intro y", "norm_num at h₀", "constructor", "nlinarith [sq_nonneg (x - 1)]", "simp only [abs_lt] at *",
              "positivity"]
    line_of = [0, 1, 2, 2, 3, 4]
    last = len(pieces) if ran_all else max(k for k, ln in enumerate(line_of) if ln <= fail_at) + 1
    r.verify.tactics = [tac(c, p, after=r.proof_offset) for p in pieces[:last]]
    target = needle or FLAT[fail_at].split(" <;> ")[-1]
    r.verify.messages = [msg(c, target, after=r.proof_offset)]
    return r


def flat_cases():
    out = [flat_rollout(k, ran) for k in range(len(FLAT)) for ran in (False, True)]
    r = rollout(STMT, "\n  intro y\n  simp")
    r.verify.tactics = [tac(r.code, "intro y"), tac(r.code, "simp")]
    r.verify.messages = [msg(r.code, "by", "unsolved goals\n⊢ False", after=r.code.index(":= by"))]
    out.append(r)
    r = rollout(STMT, "\n  intro y\n  native_decide")
    r.verify.tactics = [tac(r.code, "intro y"), tac(r.code, "native_decide")]
    r.verify.pass_lax, r.verify.banned = True, ["native_decide"]
    out.append(r)
    r = rollout(STMT, "\n  intro y\n  linarith\n  simp [h₀] at *\n  constructor <;> nlinarith [sq_nonneg x]\n  ring")
    r.verify.tactics = [tac(r.code, "intro y"), tac(r.code, "linarith")]
    r.verify.messages = [msg(r.code, "linarith")]
    out.append(r)
    r = flat_rollout(2, False)
    r.verify.timed_out = True
    out.append(r)
    return out


def is_flat(r):
    tree = parse_proof(r.proof, column_at(r.code, r.proof_offset))
    return not tree.anomalies and all(not it.blocks for it in tree.items.values())


def test_flat_proofs_equal_pvrl_phis():
    for r in flat_cases():
        assert is_flat(r), r.proof
        lin, tree = analyse(r, PvrlConfig()), tree_analyse(r, PvrlConfig())
        assert tree.phis == lin.phis and tree.tactics == lin.tactics, r.proof


def test_flat_group_advantages_equal_pvrl():
    passing = rollout(STMT, "".join("\n  " + t for t in FLAT), passed=True)
    passing.verify.tactics = [tac(passing.code, "intro y")]
    for k in range(0, len(flat_cases()), 4):
        group = [passing] + flat_cases()[k:k + 4]
        lin, _ = compute_with_info(group, cfg=PvrlConfig())
        tree, _ = compute_with_info(group, cfg=PvrlConfig(), analyse_fn=tree_analyse)
        assert all(np.array_equal(a, b) for a, b in zip(lin, tree))


def phis_of(r, cfg=PvrlConfig()):
    return analyse(r, cfg).phis, tree_analyse(r, cfg).phis


def test_recovered_have_body_keeps_siblings_and_parent():
    lin, tree = phis_of(table9())
    assert lin == [D1] * 4 + [D2] * 6
    assert tree == [D1] * 6 + [D2] + [D1] * 3


def test_unsolved_goals_at_a_have_marks_only_the_have():
    r = rollout(STMT, "\n  have h : x ≤ 3 := by\n    norm_num\n  linarith")
    c = r.code
    r.verify.tactics = [tac(c, "have h", span="have h : x ≤ 3 := by\n    norm_num"), tac(c, "norm_num"),
                        tac(c, "linarith")]
    r.verify.messages = [msg(c, "by", "unsolved goals\n⊢ x ≤ 3", after=r.proof_offset)]
    assert phis_of(r) == ([D2, D2, D2], [D2, D1, D1])


def test_failure_in_a_bullet_skips_the_bullet_rest_only():
    r = rollout(STMT, "\n  constructor\n  · nlinarith [h₀]\n    linarith\n  · linarith")
    c = r.code
    r.verify.tactics = [tac(c, "constructor"), tac(c, "nlinarith [h₀]"), tac(c, "linarith", nth=2)]
    r.verify.messages = [msg(c, "nlinarith [h₀]")]
    lin, tree = phis_of(r)
    assert lin == [D1, D2, D2, D2]
    assert tree == [D1, D2, D2, D1]


def test_thrown_root_error_after_a_recovered_have():
    r = rollout(STMT, "\n  have h : x ≤ 3 := by nlinarith\n  norm_num at h₀\n  linarith")
    c = r.code
    r.verify.tactics = [tac(c, "have h", span="have h : x ≤ 3 := by nlinarith"), tac(c, "nlinarith"),
                        tac(c, "norm_num at h₀")]
    r.verify.messages = [msg(c, "nlinarith"), msg(c, "norm_num", "simp made no progress")]
    lin, tree = phis_of(r)
    assert lin == [D2] * 4 and tree == [D1, D2, D2, D2]


def test_calc_step_body_recovers_but_a_step_term_error_propagates():
    proof = "\n  calc x = x + 0 := by ring\n    _ < 45 / 8 := by nlinarith\n  linarith"
    r = rollout(STMT, proof)
    c = r.code
    calc_span = c[c.index("calc"):c.index("\n  linarith")]
    r.verify.tactics = [tac(c, "calc", span=calc_span), tac(c, "ring"), tac(c, "nlinarith"), tac(c, "linarith", nth=1)]
    r.verify.messages = [msg(c, "nlinarith")]
    assert phis_of(r) == ([D2] * 4, [D1, D1, D2, D1])
    r.verify.messages = [msg(c, "_ < 45 / 8", "invalid 'calc' step")]
    r.verify.tactics = r.verify.tactics[:3]
    assert phis_of(r)[1] == [D2] * 4


def test_thrown_error_on_an_opener_skips_like_any_thrown_error():
    r = rollout(STMT, "\n  constructor\n  case wrong => linarith\n  linarith")
    c = r.code
    r.verify.tactics = [tac(c, "constructor"), tac(c, "case wrong", span="case wrong => linarith")]
    r.verify.messages = [msg(c, "case", "Case tag 'wrong' not found", after=r.proof_offset)]
    lin, tree = phis_of(r)
    assert tree == lin and tree[0] == D1 and set(tree[1:]) == {D2}


def test_parse_error_and_partition_fall_back_to_pvrl():
    r = table9()
    r.verify.messages.append(msg(r.code, "exact", "unexpected token 'at'"))
    assert tree_analyse(r, PvrlConfig()).phis == analyse(r, PvrlConfig()).phis
    r = table9()
    assert tree_analyse(r, PvrlConfig(attrib="partition")).phis == analyse(r, PvrlConfig(attrib="partition")).phis


@pytest.mark.parametrize("use_outcome", [True, False])
def test_nested_group_keeps_sign_and_differs_only_at_tactic_tokens(use_outcome):
    cfg = PvrlConfig(use_outcome=use_outcome)
    group = [table9(passed=True), table9(), table9(), table9()]
    lin, infos = compute_with_info(group, cfg=cfg)
    tree, _ = compute_with_info(group, cfg=cfg, analyse_fn=tree_analyse)
    assert np.all(tree[0] >= 0) and all(np.all(a <= 0) for a in tree[1:])
    tacs = infos[1]["analysis"].tactics
    firsts = [next(i for i, (s, e) in enumerate(group[1].token_offsets) if s <= t.start < e) for t in tacs]
    diff = set(np.flatnonzero(~np.isclose(lin[1], tree[1])))
    assert diff == {firsts[k] for k in (4, 5, 7, 8, 9)}
    assert np.allclose(tree[1][list(diff)] - lin[1][list(diff)], D1 - D2)
