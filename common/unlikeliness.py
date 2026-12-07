"""Unlikeliness reward of He, Fried & Welleck 2025 (arXiv 2506.02355, Sec. 4.1; reference code
rewarding-unlikely-release, ray_lean_trainer._compute_advantages): a correct proof the policy already finds likely is
worth less than a correct proof it finds unlikely, so GRPO stops only sharpening what it already samples.

Free rollouts of a group are ranked by mean token log-probability under the sampling policy, rank 0 = least likely,
and reward becomes R * (1 - beta * rank / n_free). Hinted rollouts keep plain reward: their log-probabilities are
conditioned on a forced prefix, so they are not comparable with the free ones.
"""
from __future__ import annotations

import numpy as np


def mean_logprob(r) -> float:
    lps = r.sample_logprobs[r.forced_tokens:]
    return float(np.mean(lps)) if len(lps) else 0.0


def ranks(values) -> np.ndarray:
    return np.argsort(np.argsort(np.asarray(values, dtype=float), kind="stable"), kind="stable")


def unlikely_rewards(group, base: np.ndarray, beta: float) -> np.ndarray:
    out = np.asarray(base, dtype=float).copy()
    free = [k for k, r in enumerate(group) if not r.opener]
    if beta and len(free) > 1:
        rk = ranks([mean_logprob(group[k]) for k in free])
        out[free] = out[free] * (1.0 - beta * rk / len(free))
    return out
