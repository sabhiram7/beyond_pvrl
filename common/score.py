"""The benchmark score: for each problem, the share of its samples that Lean verifies; averaged over problems.
Also the paired bootstrap used to compare two models problem by problem."""
from __future__ import annotations

import hashlib

import numpy as np


def problem_keys(rows: list[dict]) -> list[str]:
    """One key per row naming its problem. Usually problem_id, but a few ProofNet ids cover several statements, so
    an id with more than one statement (code up to proof_offset) gets a short hash of the statement appended."""
    stmts = [r["code"][: r["proof_offset"]] for r in rows]
    per_id: dict[str, set] = {}
    for r, st in zip(rows, stmts):
        per_id.setdefault(r["problem_id"], set()).add(st)
    return [r["problem_id"] if len(per_id[r["problem_id"]]) == 1
            else f"{r['problem_id']}#{hashlib.sha1(st.encode()).hexdigest()[:8]}" for r, st in zip(rows, stmts)]


def per_problem(counts: dict[str, tuple[int, int]]) -> dict[str, float]:
    """counts: problem -> (samples, verified samples). Returns problem -> share verified."""
    return {p: c / n for p, (n, c) in counts.items() if n}


def mean_score(counts: dict[str, tuple[int, int]], problems: list[str]) -> float:
    """Mean share over a fixed problem list; a problem with no samples counts as 0."""
    vals = per_problem(counts)
    return float(np.mean([vals.get(p, 0.0) for p in problems]))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], problems: list[str],
                     n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean paired difference a - b over problems with a 95% bootstrap CI."""
    d = np.array([a.get(p, 0.0) - b.get(p, 0.0) for p in problems])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}
