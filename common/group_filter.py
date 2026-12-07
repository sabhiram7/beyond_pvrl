"""Keeps only rollouts that can move the policy: a group whose outcomes all agree has zero outcome advantage, so
training on it spends GPU time on the KL term alone. Forks stay, and so do their parents in a uniform group, since
the parent's prefix carries the fork's value term. With nonzero=True a group is dropped only when every token
advantage in it is zero, so all-fail groups with process terms stay. An all-uniform step keeps everything,
because the optimizer step and scheduler must still advance."""
from __future__ import annotations

import numpy as np

from common.advantages import rewards


def informative(groups, advs, forks=(), fork_advs=(), nonzero: bool = False) -> tuple[list, list]:
    forked = {(f.problem_id, f.parent) for f in forks}
    keep_r, keep_a = [], []
    for grp, ga in zip(groups, advs):
        g = rewards(grp)
        mixed = g.min() != g.max() or (nonzero and any(np.any(np.asarray(a) != 0) for a in ga))
        for k, (r, a) in enumerate(zip(grp, ga)):
            if mixed or (r.problem_id, k) in forked:
                keep_r.append(r)
                keep_a.append(a)
    keep_r += list(forks)
    keep_a += list(fork_advs)
    if keep_r:
        return keep_r, keep_a
    return [r for g in groups for r in g], [a for ga in advs for a in ga]
