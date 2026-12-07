"""Fork at the certified leaf: where to restart a failed rollout, and how the
forks' verdicts become advantages.

For failed rollouts with an unproved claim, compile the sorry-skeleton; when it closes the goal, the
fork point is the start of the first unproved claim's value.

Advantages: each fork's continuation gets the run's credit with its m siblings as the group (outcome
only by default; the given prefix is not trained). The parent's prefix tokens get w * (V - mean group
reward), V being the siblings' pass rate, so a plan the policy can finish is credited even in an all-fail
group ("pos" keeps only the positive part, "sym" both signs, "off" none).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from common.advantages import outcome_advantage, rewards
from plan.analysis import analyse
from plan.config import preset
from plan.credit import run_requests
from plan.lean_checks import judge, plan_requests


@dataclass(frozen=True)
class ForkConfig:
    m: int = 4
    mode: str = "certified"  # the only mode; configs name it
    max_certify: int = 2  # skeleton compiles per group
    prefix_value: str = "pos"  # pos | sym | off
    w: float = 1.0
    min_prefix_tokens: int = 1


@dataclass
class ForkRequest:
    group: int
    parent: int
    n_tokens: int
    cut: int


def token_cut(offsets, cut: int) -> int:
    """Number of leading tokens whose text ends at or before char `cut`."""
    n = 0
    while n < len(offsets) and offsets[n][1] <= cut:
        n += 1
    return n


def candidates(group, pcfg) -> list[tuple[int, object, int]]:
    """(rollout index, analysis, first unproved claim's value start) for failed rollouts worth certifying."""
    out = []
    for k, r in enumerate(group):
        v = r.verify
        if v is None or v.passed or v.timed_out or v.crashed or r.truncated:
            continue
        an = analyse(r, pcfg)
        if an.abstain or an.passed:
            continue
        open_claims = [an.tree.items[i] for i, f in an.facts.items() if not f.proved]
        open_claims = [it for it in open_claims if it.claim and it.claim.value is not None]
        if open_claims:
            out.append((len(open_claims), k, an, min(it.claim.value[0] for it in open_claims)))
    return [(k, an, v0) for _, k, an, v0 in sorted(out, key=lambda x: (x[0], x[1]))]


class Forker:
    def __init__(self, cfg: ForkConfig):
        if cfg.mode != "certified":
            raise ValueError(f"unknown fork mode {cfg.mode!r}")
        self.cfg = cfg
        self.pcfg = preset("full", use_truth=False, use_necessity=False)

    def requests(self, groups, verifier, step: int) -> list[ForkRequest]:
        picks = [(g, k, an, v0) for g, grp in enumerate(groups)
                 for k, an, v0 in candidates(grp, self.pcfg)[: self.cfg.max_certify]]
        reqs = [plan_requests(an, self.pcfg) for _, _, an, _ in picks]
        flat = [q for rs in reqs for q in rs]
        results = run_requests(verifier, flat) if flat else []
        out, done, j = [], set(), 0
        for (g, k, an, v0), rs in zip(picks, reqs):
            res, j = results[j:j + len(rs)], j + len(rs)
            if g in done or not rs or not judge(an, rs, res, self.pcfg).sufficient:
                continue
            cut = len(an.proof[:v0].rstrip())
            n = token_cut(groups[g][k].token_offsets, cut)
            if self.cfg.min_prefix_tokens <= n < len(groups[g][k].token_ids):
                out.append(ForkRequest(g, k, n, cut))
                done.add(g)
        return out

    def advantages(self, group, advs: list[np.ndarray], forks: dict[int, list], credit=None) -> tuple[list, dict]:
        """Adds the prefix value to each parent's prefix tokens; returns (group advs, {parent: fork advs}).
        credit(siblings) -> per-token advantages credits the m siblings as one group (default: outcome only)."""
        advs = [np.array(a, dtype=float, copy=True) for a in advs]
        mean_g = float(rewards(group).mean()) if group else 0.0
        fork_advs = {}
        for k, fs in forks.items():
            f = rewards(fs)
            full = credit(fs) if credit else [np.full(len(x.token_ids), a) for x, a in zip(fs, outcome_advantage(f))]
            fork_advs[k] = [np.concatenate([np.zeros(x.given_tokens), np.asarray(a, dtype=float)[x.given_tokens:]])
                            for x, a in zip(fs, full)]
            bonus = self.cfg.w * (float(f.mean()) - mean_g)
            if self.cfg.prefix_value == "pos":
                bonus = max(bonus, 0.0)
            elif self.cfg.prefix_value == "off":
                bonus = 0.0
            n = fs[0].given_tokens
            advs[k][:n] += bonus
        return advs, fork_advs


def factory(**kw) -> Forker:
    return Forker(replace(ForkConfig(), **kw))
