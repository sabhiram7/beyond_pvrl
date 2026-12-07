"""Maps verdicts to a process score φ per unit (a unit is one tactic item, scored at one character
position). For a failed proof every φ is ≤ d1 < 0; for a passing proof every φ is pass_phi, as in
PVRL. None means the unit gets no process term."""
from __future__ import annotations

from plan.analysis import Analysis, body_items
from plan.attribution import block_status, linear_status
from plan.config import PlanCreditConfig
from plan.lean_checks import Verdict


def _score(status: str | None, cfg: PlanCreditConfig) -> float:
    return cfg.d1 if status == "ok" else cfg.d2


def claim_pos(an: Analysis, item_id: int, cfg: PlanCreditConfig) -> int:
    it = an.tree.items[item_id]
    if it.claim and it.claim.graded and cfg.plan_placement == "stmt_first":
        return it.claim.stmt[0]
    return it.start


def roles(an: Analysis) -> dict[int, tuple[str, int | None]]:
    """item -> (plan | leaf | assembly | container, owning claim for leaves)."""
    out: dict[int, tuple[str, int | None]] = {}
    for it in an.tree.items.values():
        out[it.id] = ("container", None) if it.container else ("assembly", None)
    for it in an.tree.claims():
        out[it.id] = ("plan", None)
        if it.claim.kind == "suffices":
            continue
        for b in body_items(an.tree, it):
            out[b.id] = ("container", it.id) if b.container else ("leaf", it.id)
    return out


def _units(an: Analysis):
    return [it for it in sorted(an.tree.items.values(), key=lambda x: x.start) if not it.container]


def passing_phis(an: Analysis, cfg: PlanCreditConfig) -> list[tuple[int, float]]:
    return [(claim_pos(an, it.id, cfg), cfg.pass_phi) for it in _units(an)]


def _uniform(an: Analysis, status: dict[int, str], cfg: PlanCreditConfig):
    return [(claim_pos(an, it.id, cfg), _score(status.get(it.id), cfg)) for it in _units(an)]


def _plan_phi(an: Analysis, v: Verdict, i: int, cfg: PlanCreditConfig) -> float:
    if not v.valid:
        return _score(an.full_status.get(i), cfg)
    if cfg.use_truth and i in v.refuted:
        return cfg.d_f
    if i in v.stmt_error or an.facts[i].stmt_error:
        return cfg.d2
    if cfg.use_necessity and not v.necessary.get(i, True):
        return cfg.d_u
    sk = v.sk_status.get(i, "ok") if cfg.use_sufficiency else an.full_status.get(i, "ok")
    return cfg.d1 if sk == "ok" else cfg.d2


def failed_phis(an: Analysis, v: Verdict | None, cfg: PlanCreditConfig) -> list[tuple[int, float]]:
    if an.abstain or cfg.mode == "pvrl_linear":
        return _uniform(an, linear_status(an.tree, an.full_events), cfg)
    if cfg.mode == "block" or not an.tree.claims():
        return _uniform(an, an.full_status, cfg)
    role = roles(an)
    full = an.full_status
    if cfg.mode == "leaf_outcome":
        all_proved = all(f.proved for f in an.facts.values())
        return [(claim_pos(an, it.id, cfg),
                 (cfg.d1 if all_proved else cfg.d2) if role[it.id][0] == "plan" else _score(full.get(it.id), cfg))
                for it in _units(an)]
    v = v or Verdict()
    use_sk = cfg.use_sufficiency and v.valid
    out = []
    for it in _units(an):
        kind, owner = role[it.id]
        if kind == "plan":
            phi = _plan_phi(an, v, it.id, cfg)
        elif kind == "leaf":
            if cfg.refuted_body == "none" and owner in v.refuted and cfg.use_truth:
                continue
            if an.full_timed_out:
                phi = cfg.timeout_leaf_phi
            else:
                phi = _score(full.get(it.id), cfg)
        else:
            phi = _score((v.sk_status if use_sk else full).get(it.id), cfg)
        if phi is not None:
            out.append((claim_pos(an, it.id, cfg), phi))
    return out


def unit_phis(an: Analysis, v: Verdict | None, cfg: PlanCreditConfig) -> list[tuple[int, float]]:
    return passing_phis(an, cfg) if an.passed else failed_phis(an, v, cfg)
