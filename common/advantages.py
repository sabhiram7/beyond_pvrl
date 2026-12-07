"""The group-relative outcome advantage that PVRL's objective uses: (g - mean) / (sample std + 1e-4), as TRL
computes it. A group whose rewards are all equal gets zero. Also an outcome-only credit function, which credits
every token of a rollout with its outcome advantage and no process term (the default for fork siblings)."""
from __future__ import annotations

import numpy as np

STD_EPS = 1e-4


def outcome_advantage(g, eps: float = STD_EPS) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    if len(g) < 2:
        return np.zeros_like(g)
    return (g - g.mean()) / (g.std(ddof=1) + eps)


def rewards(group) -> np.ndarray:
    return np.array([1.0 if (r.verify is not None and r.verify.passed) else 0.0 for r in group])


def outcome_only(group, verifier=None, cfg=None) -> list[np.ndarray]:
    a = outcome_advantage(rewards(group))
    return [np.full(len(r.token_ids), float(x)) for r, x in zip(group, a)]


def factory(**_):
    return outcome_only
