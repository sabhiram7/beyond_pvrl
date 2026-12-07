"""pass@k from n samples per problem (unbiased estimator) and a paired bootstrap between two arms."""
from __future__ import annotations

import hashlib
from math import comb

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        raise ValueError(f"need n >= k, got n={n}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def problem_keys(rows: list[dict]) -> list[str]:
    """One key per row naming its problem. Usually problem_id, but a few ProofNet ids cover several statements, so
    an id with more than one statement (code up to proof_offset) gets a short hash of the statement appended."""
    stmts = [r["code"][: r["proof_offset"]] for r in rows]
    per_id: dict[str, set] = {}
    for r, st in zip(rows, stmts):
        per_id.setdefault(r["problem_id"], set()).add(st)
    return [r["problem_id"] if len(per_id[r["problem_id"]]) == 1
            else f"{r['problem_id']}#{hashlib.sha1(st.encode()).hexdigest()[:8]}" for r, st in zip(rows, stmts)]


def per_problem(counts: dict[str, tuple[int, int]], k: int) -> dict[str, float]:
    """counts: problem -> (n, c)."""
    return {p: pass_at_k(n, c, k) for p, (n, c) in counts.items()}


def mean_pass(counts: dict[str, tuple[int, int]], k: int, problems: list[str]) -> float:
    """Mean over a fixed problem list; a problem with no samples counts as 0."""
    vals = per_problem({p: v for p, v in counts.items() if v[0] >= k}, k)
    return float(np.mean([vals.get(p, 0.0) for p in problems]))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], problems: list[str],
                     n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean paired difference a - b over problems with a 95% bootstrap CI."""
    d = np.array([a.get(p, 0.0) - b.get(p, 0.0) for p in problems])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}
