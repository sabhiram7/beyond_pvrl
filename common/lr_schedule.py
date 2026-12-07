"""Learning-rate multipliers. `linear` decays to 0 over the whole run (it froze the policy by step 300 of 416,
why_flat §C). `constant_tail` holds the rate and applies a cosine decay over the last `tail` share of steps."""
from __future__ import annotations

import math


def lr_factor(kind: str, step: int, total: int, tail: float = 0.1) -> float:
    if kind == "linear":
        return max(0.0, 1.0 - step / total)
    if kind == "constant_tail":
        start = total * (1.0 - tail)
        if step <= start or tail <= 0:
            return 1.0
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - start) / (total - start))))
    raise ValueError(kind)
