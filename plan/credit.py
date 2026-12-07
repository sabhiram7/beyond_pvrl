"""The tree-shaped credit function the trainer plugs in: one advantage per completion token for every
rollout in a group. Extra Lean calls are collected for the whole group and sent in one
verify_many call per timeout value."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plan.analysis import Analysis, analyse
from plan.config import PlanCreditConfig
from plan.lean_checks import Request, Verdict, judge, plan_requests
from plan.phi import unit_phis
from plan.tokens import outcome_advantages, token_advantages


@dataclass
class RolloutReport:
    analysis: Analysis
    verdict: Verdict | None
    phis: list[tuple[int, float]]


def run_requests(verifier, reqs: list[Request]) -> list:
    results: list = [None] * len(reqs)
    by_timeout: dict[float, list[int]] = {}
    for k, r in enumerate(reqs):
        by_timeout.setdefault(r.timeout, []).append(k)
    for timeout, idx in sorted(by_timeout.items()):
        out = verifier.verify_many([reqs[k].code for k in idx], timeout)
        for k, vr in zip(idx, out):
            results[k] = vr
    return results


def assess_group(group, verifier, cfg: PlanCreditConfig) -> list[RolloutReport]:
    analyses = [analyse(r, cfg) for r in group]
    reqs = [plan_requests(an, cfg) for an in analyses]
    flat = [q for rs in reqs for q in rs]
    results = run_requests(verifier, flat) if flat else []
    reports, k = [], 0
    for an, rs in zip(analyses, reqs):
        verdict = judge(an, rs, results[k:k + len(rs)], cfg) if rs else None
        k += len(rs)
        reports.append(RolloutReport(an, verdict, unit_phis(an, verdict, cfg)))
    return reports


def advantages_from_reports(group, reports: list[RolloutReport], cfg: PlanCreditConfig) -> list[np.ndarray]:
    g = np.array([1.0 if r.analysis.passed else 0.0 for r in reports])
    a_out = cfg.outcome_advantage(g) if cfg.outcome_advantage else outcome_advantages(g, cfg.std_eps)
    mean_g = float(g.mean()) if len(g) else 0.0
    return [token_advantages(len(r.token_ids), r.token_offsets, float(a), mean_g, rep.phis)
            for r, rep, a in zip(group, reports, a_out)]


def compute_token_advantages_with_reports(group, verifier, cfg: PlanCreditConfig):
    reports = assess_group(group, verifier, cfg)
    return advantages_from_reports(group, reports, cfg), reports


def compute_token_advantages(group, verifier, cfg: PlanCreditConfig | None = None) -> list[np.ndarray]:
    return compute_token_advantages_with_reports(group, verifier, cfg or PlanCreditConfig())[0]


def factory(preset_name: str = "full", **overrides):
    """Trainer plug-in (`credit: "plan.credit:factory"`): returns fn(group, verifier) -> advantages."""
    from plan.config import preset
    cfg = preset(preset_name, **overrides)
    return lambda group, verifier: compute_token_advantages(group, verifier, cfg)
