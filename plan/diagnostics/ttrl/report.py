"""Coverage table of a TTRL run against base sampling: per logged step, problems with a verified proof (any rollout,
free only), and base coverage at the same per-problem budget (free, and with the same hint mix) and at a uniform
budget equal to the run's mean samples per problem.

    python -m plan.diagnostics.ttrl.report --metrics run/metrics.jsonl --base ttrl_base_counts.json [--every 25]
"""
from __future__ import annotations

import argparse
import json

from common.ttrl import miss_prob


def uniform(base: dict, n: float) -> float:
    return sum(1.0 - miss_prob(b["n"], b["c"], int(round(n))) for b in base.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--every", type=int, default=25)
    a = ap.parse_args()
    base = json.load(open(a.base))
    rows = [json.loads(x) for x in open(a.metrics) if x.strip()]
    print("| step | samples/problem | unsolved mean | coverage | free-only | base matched | base+hints matched "
          "| base uniform | s/step |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["step"] % a.every and r is not rows[-1]:
            continue
        print(f"| {r['step']} | {r['samples_per_problem']:.0f} | {r['samples_unsolved_mean']:.0f} | {r['coverage']} | "
              f"{r['coverage_free']} | {r['base_cov_matched']:.1f} | {r['base_mix_cov_matched']:.1f} | "
              f"{uniform(base, r['samples_per_problem']):.1f} | {r['t_step']:.0f} |")


if __name__ == "__main__":
    main()
