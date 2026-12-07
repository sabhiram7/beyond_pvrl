"""Two TTRL runs side by side, step by step: coverage (any rollout, free only) of each, and each run's base-matched
coverage at its own per-problem budget, so the gap over base can be compared as well as the raw coverage.

    python -m plan.diagnostics.ttrl.compare --a ttrl_s200/metrics.jsonl --b ttrl_unlikely_s200/metrics.jsonl [--every 10]
"""
from __future__ import annotations

import argparse
import json


def load(path: str) -> dict:
    return {r["step"]: r for r in (json.loads(x) for x in open(path) if x.strip())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    ra, rb = load(a.a), load(a.b)
    steps = sorted(set(ra) & set(rb))
    print("| step | A cov | A free | A base matched | A − base | B cov | B free | B base matched | B − base | B − A |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in steps:
        if s % a.every and s != steps[-1]:
            continue
        x, y = ra[s], rb[s]
        print(f"| {s} | {x['coverage']} | {x['coverage_free']} | {x['base_cov_matched']:.1f} | "
              f"{x['coverage'] - x['base_cov_matched']:+.1f} | {y['coverage']} | {y['coverage_free']} | "
              f"{y['base_cov_matched']:.1f} | {y['coverage'] - y['base_cov_matched']:+.1f} | "
              f"{y['coverage'] - x['coverage']:+d} |")


if __name__ == "__main__":
    main()
