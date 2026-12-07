"""Per-step rollout statistics used for monitoring and the abort rules."""
from __future__ import annotations

import os

import numpy as np

from pvrl.credit import PvrlConfig, analyse


def rollout_stats(groups) -> dict:
    flat = [r for g in groups for r in g]
    v = [r.verify for r in flat]
    g = np.array([1.0 if x.passed else 0.0 for x in v])
    per_group = [np.array([1.0 if r.verify.passed else 0.0 for r in grp]) for grp in groups]
    ans = [analyse(r, PvrlConfig()) for r in flat]
    failed = [a for a, x in zip(ans, v) if not x.passed and not x.timed_out and not x.crashed]
    return {
        "reward": float(g.mean()),
        "pass_lax": float(np.mean([x.pass_lax for x in v])),
        "all_pass_groups": float(np.mean([p.min() == 1 for p in per_group])),
        "all_fail_groups": float(np.mean([p.max() == 0 for p in per_group])),
        "identical_groups": float(np.mean([len({r.completion for r in grp}) == 1 for grp in groups])),
        "completion_len": float(np.mean([len(r.token_ids) for r in flat])),
        "max_completion_len": int(max(len(r.token_ids) for r in flat)),
        "truncated": float(np.mean([r.truncated for r in flat])),
        "timeout": float(np.mean([x.timed_out for x in v])),
        "crashed": float(np.mean([x.crashed for x in v])),
        "banned": float(np.mean([x.pass_lax and bool(x.banned) for x in v])),
        "axiom_rejected": float(np.mean([x.pass_lax and not x.passed for x in v])),
        "verify_seconds": float(np.mean([x.seconds for x in v])),
        "tactics_per_rollout": float(np.mean([len(a.tactics) for a in ans])),
        "tail_tactic_frac": float(np.mean([any(t.source == "text" for t in a.tactics) for a in failed])) if failed else 0.0,
        "unattributable": float(np.mean([a.unattributable for a in failed])) if failed else 0.0,
        "tactic_reward": float(np.mean([np.mean(a.phis) for a in ans if a.phis])) if any(a.phis for a in ans) else 0.0,
    }


def process_share(pairs) -> float:
    """Share of sum |A_t| over (rollout, advantages) pairs that is not the outcome term. A rollout's outcome term
    is its median advantage (process terms sit on a few first tokens); a fork's given prefix is left out."""
    proc = out = 0.0
    for r, a in pairs:
        a = np.asarray(a, dtype=float)[r.given_tokens:]
        if not len(a):
            continue
        med = float(np.median(a))
        proc += float(np.abs(a - med).sum())
        out += abs(med) * len(a)
    return proc / (proc + out) if proc + out else 0.0


ABORT_RULES = {
    "kl": lambda h: np.mean([m["kl"] for m in h[-10:]]) > 0.05,
    "truncated": lambda h: len(h) >= 10 and np.mean([m["truncated"] for m in h[-10:]]) > 0.10,
    "logprob_gap": lambda h: len(h) >= 5 and np.mean([m["logprob_gap"] for m in h[-5:]]) > 0.05,
    "identical_groups": lambda h: len(h) >= 20 and np.mean([m["identical_groups"] for m in h[-20:]]) > 0.2,
    "reward_at_100": lambda h: h[-1]["step"] == 100 and len(h) >= 100 and
                               np.mean([m["reward"] for m in h[-10:]]) < np.mean([m["reward"] for m in h[:10]]) - 0.02,
    "banned": lambda h: len(h) >= 20 and np.mean([m["banned"] + m["axiom_rejected"] for m in h[-20:]]) > 0.01,
    "crashed": lambda h: len(h) >= 10 and np.mean([m["crashed"] for m in h[-10:]]) > 0.02,
}


def check_abort(history: list[dict], timeout_calib: float | None = None) -> list[str]:
    skip = set(filter(None, os.environ.get("ARL_ABORT_SKIP", "").split(",")))
    fired = [name for name, rule in ABORT_RULES.items() if name not in skip and history and rule(history)]
    if timeout_calib is not None and len(history) >= 10 and \
            np.mean([m["timeout"] for m in history[-10:]]) > max(2 * timeout_calib, timeout_calib + 0.02):
        fired.append("timeout_vs_calibration")
    return fired
