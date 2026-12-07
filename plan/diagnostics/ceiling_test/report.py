"""Summarises the ceiling test: per-problem strict passes out of the new samples, the distinct passing
proofs, a beta-binomial fit of the per-sample success rate over the newly solved problems, and the
pass@k curve on all 244 MiniF2F problems (existing 64-sample eval for the solved ones).

    python report.py --samples shard1.jsonl.gz ... --verify verify_ceiling.jsonl --eval_dir <8x eval> --out report.json
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re

import numpy as np
from math import lgamma

from common.passk import pass_at_k

WS = re.compile(r"\s+")


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def per_problem(samples, ver):
    out = collections.defaultdict(lambda: {"n": 0, "c": 0, "passing": []})
    for r in samples:
        d = out[r["problem_id"]]
        d["n"] += 1
        if ver.get(r["code"], {}).get("passed"):
            d["c"] += 1
            d["passing"].append(r["code"])
    return out


def betaln(x, y):
    return lgamma(x) + lgamma(y) - lgamma(x + y)


def beta_binom_nll(a, b, ns, cs):
    return -sum(lgamma(n + 1) - lgamma(c + 1) - lgamma(n - c + 1) + betaln(c + a, n - c + b) - betaln(a, b)
                for n, c in zip(ns, cs))


def fit_beta(ns, cs):
    grid = [(a, b) for a in np.exp(np.linspace(np.log(0.01), np.log(5), 60)) for b in np.exp(np.linspace(np.log(0.5), np.log(5000), 80))]
    a, b = min(grid, key=lambda p: beta_binom_nll(p[0], p[1], ns, cs))
    return [float(a), float(b)]


def curve(old, new, zero_ids, ks):
    out = {}
    for k in ks:
        tot = 0.0
        for p, (n, c) in old.items():
            if p in zero_ids:
                n2, c2 = new[p]["n"], new[p]["c"]
                tot += pass_at_k(n2, c2, k) if n2 >= k else float("nan")
            else:
                tot += pass_at_k(n, c, k) if n >= k else 1 - (1 - c / n) ** k
        out[k] = 100 * tot / len(old)
    return out


def main():
    from plan.diagnostics.why_flat.evalbins import counts, load_arm
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--verify", required=True)
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ver = {r["code"]: r for r in read(a.verify)}
    new = per_problem([x for p in a.samples for x in read(p)], ver)
    old = counts(load_arm(a.eval_dir, "base", "minif2f"))
    zero_ids = {p for p, (n, c) in old.items() if c == 0}
    solved = {p: d for p, d in new.items() if d["c"] > 0}
    ns = [d["n"] for d in new.values()]
    cs = [d["c"] for d in new.values()]
    ab = fit_beta(ns, cs)
    res = {"problems": len(new), "solved": len(solved), "counts": {p: d["c"] for p, d in sorted(new.items())},
           "samples_per_problem": sorted(set(ns)), "beta_ab": ab,
           "mean_rate_all_zero": float(ab[0] / (ab[0] + ab[1])),
           "mean_rate_solved": float(np.mean([d["c"] / d["n"] for d in solved.values()])) if solved else 0.0,
           "curve": curve(old, new, zero_ids, [1, 32, 64, 256, 1024]),
           "passing": {p: sorted(set(d["passing"])) for p, d in solved.items()},
           "timeouts": sum(1 for r in ver.values() if r.get("timed_out"))}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print({k: v for k, v in res.items() if k not in ("passing", "counts")})
    print("counts of solved:", sorted((d["c"], p) for p, d in solved.items()))


if __name__ == "__main__":
    main()
