"""Places per-unit process terms on tokens: each term lands on the token that covers the unit's
scoring position (PVRL's first-token placement), on top of the outcome advantage every token gets."""
from __future__ import annotations

import numpy as np


def token_at(offsets, pos: int) -> int | None:
    """Index of the token whose span covers pos, else the first token starting after it."""
    after = None
    for k, (s, e) in enumerate(offsets):
        if s <= pos < e:
            return k
        if after is None and s >= pos and e > s:
            after = k
    return after


def outcome_advantages(g: np.ndarray, eps: float) -> np.ndarray:
    """The group-relative (g - mean) / (std + eps) with the sample std; common's version when available."""
    try:
        from common.advantages import outcome_advantage
        return np.asarray(outcome_advantage(g), dtype=float)
    except ImportError:
        pass
    if len(g) < 2:
        return np.zeros_like(g, dtype=float)
    return (g - g.mean()) / (g.std(ddof=1) + eps)


def token_advantages(n_tokens: int, offsets, a_out: float, mean_g: float,
                     phis: list[tuple[int, float]]) -> np.ndarray:
    adv = np.full(n_tokens, a_out, dtype=float)
    for pos, phi in phis:
        k = token_at(offsets, pos)
        if k is not None and k < n_tokens:
            adv[k] += phi - mean_g
    return adv
