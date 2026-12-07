"""Tree-PVRL against the real REPL (ARL_LEAN=1 on a machine with the Mathlib build): a group with one passing
proof, a flat failure and a failure inside a have body that Lean recovers from. Flat: tree equals PVRL;
nested: PVRL marks the have and everything after it, tree marks only the failing body tactic and the body
tactics Lean skipped."""
import os

import numpy as np
import pytest

from common.tests.fake_lean import char_tokens
from common.tests.test_lean_golden import GOOD, STMT, run
from pvrl.credit import PvrlConfig, analyse, compute_with_info
from pvrl.tree_credit import analyse as tree_analyse

pytestmark = pytest.mark.skipif(not os.environ.get("ARL_LEAN"), reason="set ARL_LEAN=1 on the box")

NESTED = ("\n  have h₂ : x ≤ 1 := by\n    nlinarith [h₀]\n    linarith\n"
          "  have h₃ : (x - 2) * (x + 2) = 0 := by nlinarith\n  have h₄ : x + 2 ≠ 0 := by linarith\n"
          "  have h₅ : x - 2 = 0 := by\n    rcases _root_.mul_eq_zero.mp h₃ with h | h\n    · exact h\n"
          "    · exact absurd h h₄\n  linarith")
FLAT = "\n  norm_num at h₁\n  linarith\n  nlinarith [h₀]"


@pytest.fixture(scope="module")
def ver():
    from common.verifier import Verifier
    v = Verifier(workers=3)
    yield v
    v.close()


def tokenised(r):
    r.token_ids, r.token_offsets = char_tokens(r.completion)
    return r


def test_real_group_tree_vs_linear(ver):
    good, flat, nested = (tokenised(run(ver, p, timeout=60.0)) for p in (GOOD, FLAT, NESTED))
    assert good.verify.passed and not flat.verify.passed and not nested.verify.passed
    lin, tree = analyse(nested, PvrlConfig()), tree_analyse(nested, PvrlConfig())
    heads = [nested.proof[t.start:].split()[0] for t in lin.tactics]
    print("nested", list(zip(heads, lin.phis, tree.phis)), [m["text"][:40] for m in nested.verify.messages])
    body_end = nested.proof.index("  have h₃")
    first_bad = next(k for k, t in enumerate(lin.tactics) if t.start >= nested.proof.index("nlinarith [h₀]"))
    assert lin.phis == [-0.05] * lin.first_error + [-0.1] * (len(lin.phis) - lin.first_error)
    assert heads[lin.first_error] == "have"
    want = [-0.1 if first_bad <= k and t.start < body_end else -0.05 for k, t in enumerate(lin.tactics)]
    assert tree.phis == want
    assert analyse(flat, PvrlConfig()).phis == tree_analyse(flat, PvrlConfig()).phis
    group = [good, flat, nested]
    a_lin, _ = compute_with_info(group, cfg=PvrlConfig())
    a_tree, _ = compute_with_info(group, cfg=PvrlConfig(), analyse_fn=tree_analyse)
    assert np.array_equal(a_lin[0], a_tree[0]) and np.array_equal(a_lin[1], a_tree[1])
    assert np.all(a_tree[1] <= 0) and np.all(a_tree[2] <= 0) and np.all(a_tree[0] >= 0)
    changed = int((~np.isclose(a_lin[2], a_tree[2])).sum())
    assert changed == sum(a != b for a, b in zip(lin.phis, tree.phis)) > 0
