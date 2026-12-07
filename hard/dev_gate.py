"""Compares two dev-set evals by problem and prints the gate numbers: mean pass rate, pass@k, the same on the band of
problems the base solves sometimes, and problems with at least one pass, each with a paired bootstrap CI. Inputs are `common.eval_verify` outputs matched on `code`, with samples
files giving each code's problem.

    python -m hard.dev_gate --base_samples a.gz --base_verify a.jsonl [--new_samples b.gz --new_verify b.jsonl]
"""
from __future__ import annotations

import argparse
import gzip
import json

import numpy as np


def pass_counts(samples: str, verify: str) -> dict:
    ok = {}
    for line in open(verify):
        r = json.loads(line)
        ok[r["code"]] = r["passed"]
    out = {}
    with gzip.open(samples, "rt") as f:
        for line in f:
            r = json.loads(line)
            n, c = out.get(r["problem_id"], (0, 0))
            out[r["problem_id"]] = (n + 1, c + int(ok.get(r["code"], False)))
    return out


def pass_at(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def compare(base: dict, new: dict, seed: int = 0, reps: int = 2000, band_hi: float = 47 / 64) -> dict:
    """Paired per-problem comparison. `band` is the problems the base solves sometimes (0 < rate <= 47/64), where
    research/ceiling_test.md puts nearly all the reachable gain."""
    ids = sorted(set(base) & set(new))
    a = np.array([base[i][1] / base[i][0] for i in ids])
    b = np.array([new[i][1] / new[i][0] for i in ids])
    n_min = min(min(base[i][0] for i in ids), min(new[i][0] for i in ids))
    band = (a > 0) & (a <= band_hi)
    rng = np.random.default_rng(seed)

    def ci(x):
        d = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)]
        return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]

    return {"prompts": len(ids), "base_rate": float(a.mean()), "new_rate": float(b.mean()),
            "diff": float((b - a).mean()), "ci": ci(b - a),
            "band_prompts": int(band.sum()), "band_diff": float((b - a)[band].mean()) if band.any() else 0.0,
            "band_ci": ci((b - a)[band]) if band.any() else [0.0, 0.0],
            "solved_base": int((a > 0).sum()), "solved_new": int((b > 0).sum()),
            **{f"pass@{k}": pass_rows(base, new, ids, k, ci) for k in (1, 8, 32) if k <= n_min}}


def pass_rows(base: dict, new: dict, ids: list, k: int, ci) -> dict:
    pa = np.array([pass_at(*base[i], k) for i in ids])
    pb = np.array([pass_at(*new[i], k) for i in ids])
    return {"base": float(pa.mean()), "new": float(pb.mean()), "diff": float((pb - pa).mean()), "ci": ci(pb - pa)}


def summary(counts: dict, k: int = 32, band_hi: float = 47 / 64) -> dict:
    """One model's gate numbers: pass@k, mean rate, and the band of problems it solves sometimes."""
    rates = np.array([c / n for n, c in counts.values()])
    band = (rates > 0) & (rates <= band_hi)
    return {"problems": len(counts), f"pass@{k}": float(np.mean([pass_at(n, c, k) for n, c in counts.values()])),
            "rate": float(rates.mean()), "solved_any": int((rates > 0).sum()), "band_problems": int(band.sum()),
            "band_rate": float(rates[band].mean()) if band.any() else 0.0}


def main():
    ap = argparse.ArgumentParser()
    for k in ("base_samples", "base_verify"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("new_samples", "new_verify"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args()
    base = pass_counts(a.base_samples, a.base_verify)
    if a.new_samples is None:
        print(json.dumps(summary(base), indent=1))
        return
    print(json.dumps(compare(base, pass_counts(a.new_samples, a.new_verify)), indent=1))


if __name__ == "__main__":
    main()
