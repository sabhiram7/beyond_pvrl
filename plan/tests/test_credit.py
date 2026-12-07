"""End-to-end credit with a scripted verifier standing in for Lean: verdicts, φ placement,
sign preservation, the presets and every fallback path."""
import numpy as np
import pytest

from plan.config import PlanCreditConfig, preset
from plan.credit import compute_token_advantages_with_reports
from plan.ptypes import VerifyResult
from plan.tokens import token_at
from plan.tests.helpers import THM, ScriptedVerifier, code_of, markers, msg_at, rollout

PROOF = """
  have h2 : x ≤ 1 := by
    nlinarith [h₀]
  have h3 : x ≥ 2 := by nlinarith
  have h4 : x ≠ 7 := by norm_num
  nlinarith [h2, h3]
```"""


def full_messages(proof=PROOF):
    return [msg_at(code_of(THM, proof), "nlinarith [h₀]")]


def lean(neg_ok=("h2",), false_ok=(), sc_hits=(), skeleton=None, drop_markers=False, rm_errors=False):
    """Scripted Lean: which refutations succeed, by claim name."""
    def respond(code):
        if "plan_neg_" in code or "plan_sc_" in code:
            msgs = [] if drop_markers else markers(code)
            for line in code.splitlines():
                s = line.strip()
                for kind, ok in (("neg", neg_ok), ("false", false_ok), ("sc", sc_hits)):
                    if s.startswith(f"have plan_{kind}_"):
                        nxt = code[code.index(s):].split("\n")
                        target = next(l for l in nxt[1:] if l.strip().startswith("have ") and "plan_" not in l)
                        name = target.split()[1]
                        hit = name in ok
                        if (kind == "sc") == hit:
                            text = "Found problems!\nx := 3" if kind == "sc" else "linarith failed"
                            msgs.append(msg_at(code, s, text))
            return msgs
        if "have h4" not in code:
            return [msg_at(code, "nlinarith [h2, h3]")] if rm_errors else []
        return skeleton if skeleton is not None else []
    return ScriptedVerifier(respond)


def run(verifier, cfg=None, proof=PROOF, msgs=None, passed_peer=True, **kw):
    group = [rollout(proof, full_messages(proof) if msgs is None else msgs, **kw)]
    if passed_peer:
        group.append(rollout("\n  nlinarith [h₀, h₁]\n```", [], passed=True))
    advs, reps = compute_token_advantages_with_reports(group, verifier, cfg or PlanCreditConfig())
    return group, advs, reps


def phi_at(rep, needle, proof=PROOF):
    pos = proof.index(needle)
    return dict(rep.phis).get(pos)


def test_full_plan_verdicts_and_phis():
    cfg = PlanCreditConfig()
    group, advs, reps = run(lean(), cfg)
    rep = reps[0]
    v = rep.verdict
    by_name = {rep.analysis.tree.items[i].claim.names[0]: i for i in rep.analysis.facts}
    assert v.valid and v.sufficient
    assert v.refuted == {by_name["h2"]: "neg"}
    assert not v.necessary[by_name["h4"]] and v.necessary[by_name["h3"]]
    assert phi_at(rep, "x ≤ 1") == cfg.d_f
    assert phi_at(rep, "nlinarith [h₀]") is None
    assert phi_at(rep, "x ≥ 2") == cfg.d1
    assert phi_at(rep, "x ≠ 7") == cfg.d_u
    assert phi_at(rep, "nlinarith [h2, h3]") == cfg.d1


def test_advantage_values_and_sign():
    cfg = PlanCreditConfig()
    group, advs, reps = run(lean(), cfg)
    g = np.array([0.0, 1.0])
    a_out = (g - g.mean()) / (g.std(ddof=1) + cfg.std_eps)
    k = token_at(group[0].token_offsets, PROOF.index("x ≤ 1"))
    assert advs[0][k] == pytest.approx(a_out[0] + cfg.d_f - 0.5)
    assert np.all(advs[0] <= 0) and np.all(advs[1] >= 0)
    assert len(advs[0]) == len(group[0].token_ids)


def test_vacuous_context_blocks_refutation():
    _, _, reps = run(lean(false_ok=("h2", "h3", "h4")))
    v = reps[0].verdict
    assert v.refuted == {} and v.vacuous_context


def test_unreached_attempts_never_refute():
    _, _, reps = run(lean(drop_markers=True))
    v = reps[0].verdict
    assert v.refuted == {} and v.unreached and not v.tested


def test_slim_check_counterexample_refutes():
    _, _, reps = run(lean(neg_ok=(), sc_hits=("h3",)))
    names = {i: reps[0].analysis.tree.items[i].claim.names[0] for i in reps[0].verdict.refuted}
    assert list(names.values()) == ["h3"]
    _, _, reps = run(lean(neg_ok=(), sc_hits=("h3",)), preset("no_slim_check"))
    assert reps[0].verdict.refuted == {}


def test_insufficient_skeleton_charges_assembly_only():
    cfg = PlanCreditConfig()
    v = lean()
    old = v.respond
    v.respond = lambda c: [msg_at(c, "nlinarith [h2, h3]")] if ("plan_" not in c and "have h4" in c) else old(c)
    _, _, reps = run(v, cfg)
    rep = reps[0]
    assert rep.verdict.sufficient is False
    assert phi_at(rep, "nlinarith [h2, h3]") == cfg.d2
    assert phi_at(rep, "x ≥ 2") == cfg.d1
    assert not rep.verdict.removal_unneeded


def test_skeleton_timeout_falls_back_without_refutation():
    v = lean()
    old = v.respond
    v.respond = lambda c: VerifyResult(False, [], [], True, 20.0) if ("plan_" not in c and "have h4" in c) else old(c)
    _, advs, reps = run(v)
    rep = reps[0]
    assert not rep.verdict.valid and rep.verdict.refuted == {}
    assert all(phi <= -0.05 for _, phi in rep.phis)


def test_full_timeout_drops_leaf_terms_but_grades_plan():
    cfg = PlanCreditConfig()
    _, _, reps = run(lean(), cfg, msgs=[], timed_out=True)
    rep = reps[0]
    assert phi_at(rep, "norm_num") is None and phi_at(rep, "nlinarith\n") is None
    assert phi_at(rep, "x ≤ 1") == cfg.d_f
    assert len(rep.verdict.tested) == 3


def test_parse_error_abstains_to_linear_rule():
    msgs = [msg_at(code_of(THM, PROOF), "nlinarith [h₀]", "unexpected token ']'")]
    v = lean()
    _, _, reps = run(v, msgs=msgs)
    assert reps[0].analysis.abstain and reps[0].verdict is None and v.calls == []
    assert phi_at(reps[0], "nlinarith [h2, h3]") == -0.1


@pytest.mark.parametrize("name", ["block", "pvrl_linear", "leaf_outcome"])
def test_modes_without_extra_calls(name):
    v = lean()
    cfg = preset(name)
    _, advs, reps = run(v, cfg)
    assert v.calls == []
    assert np.all(advs[0] <= 0) and np.all(advs[1] >= 0)
    rep = reps[0]
    if name == "pvrl_linear":
        assert phi_at(rep, "x ≥ 2", ) == cfg.d2
    if name == "block":
        assert phi_at(rep, "x ≥ 2") == cfg.d1 and phi_at(rep, "nlinarith [h2, h3]") == cfg.d1
    if name == "leaf_outcome":
        assert phi_at(rep, "x ≥ 2") == cfg.d2


@pytest.mark.parametrize("name", ["full", "no_truth", "no_necessity", "no_sufficiency",
                                  "refuted_body_leaf", "claim_first"])
def test_presets_keep_sign(name):
    cfg = preset(name)
    _, advs, reps = run(lean(), cfg)
    assert np.all(advs[0] <= 0) and np.all(advs[1] >= 0)
    phis = dict(reps[0].phis)
    if name == "no_truth":
        assert PROOF.index("x ≤ 1") not in phis or phis[PROOF.index("x ≤ 1")] != cfg.d_f
    if name == "claim_first":
        assert phis[PROOF.index("have h2")] == cfg.d_f


def test_lean_calls_are_batched_by_timeout():
    v = lean()
    run(v)
    timeouts = [t for _, t in v.calls]
    assert len(v.calls) == 4
    assert sorted(set(timeouts)) == [20.0, 60.0]


def test_all_pass_group_has_no_extra_calls_and_positive_terms():
    v = lean()
    group = [rollout("\n  nlinarith [h₀, h₁]\n```", [], passed=True) for _ in range(2)]
    advs, reps = compute_token_advantages_with_reports(group, v, PlanCreditConfig())
    assert v.calls == [] and all(np.all(a >= 0) for a in advs)
    assert all(np.allclose(a, 0.0) for a in advs)


def test_dotted_use_of_unproved_claim_is_not_proved():
    from plan.analysis import analyse
    proof = "\n  have h1 : x ≤ 1 ∧ x ≥ 0 := by\n    nlinarith [h₀]\n  have h2 : x ≤ 1 := by exact h1.1\n  linarith\n```"
    an = analyse(rollout(proof, full_messages(proof)), PlanCreditConfig())
    f = {an.tree.items[i].claim.names[0]: x for i, x in an.facts.items()}
    assert not f["h2"].proved and f["h2"].clears == ("h1",)


def test_slim_check_attempts_never_clear_and_contradiction_skips_negation():
    proof = "\n  by_contra hc\n  have h1 : x ≤ 1 := by\n    nlinarith [h₀]\n  linarith\n```"
    v = lean()
    run(v, proof=proof, msgs=[msg_at(code_of(THM, proof), "nlinarith [h₀]")])
    codes = [c for c, _ in v.calls]
    assert not any("plan_neg_" in c for c in codes)
    sc = [c for c in codes if "plan_sc_" in c]
    assert sc and "try clear" not in sc[0]


def test_passed_flag_needs_clean_proof():
    from plan.analysis import analyse
    r = rollout("\n  sorry\n```", [], passed=True)
    assert not analyse(r, PlanCreditConfig()).passed


def test_intro_on_a_negated_goal_disables_negation_refutation():
    thm = "theorem n (n : ℕ) (h : 2 < n) : 12 ^ n - 10 ^ n ≠ 2 := by"
    proof = "\n  intro hc\n  have h1 : 12 ^ n - 10 ^ n ≥ 4 := by\n    omega\n  omega\n```"
    v = lean()
    group = [rollout(proof, [msg_at(code_of(thm, proof), "omega")], theorem=thm)]
    compute_token_advantages_with_reports(group, v, PlanCreditConfig())
    assert not any("plan_neg_" in c for c, _ in v.calls) and any("plan_sc_" in c for c, _ in v.calls)
