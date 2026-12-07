"""Tests the "fewer distinct proofs -> flat pass@32" story: where the lost diversity sits (by base
pass-count bin), whether it sits on the problems pass@32 depends on, and the arm-level vs
problem-level correlation. Also prints the sensitivity of pass@k to a problem's pass rate.

    python -m plan.diagnostics.why_flat.diversity --eval_dir outputs/8x/outputs/eval
"""
from __future__ import annotations

import argparse

import numpy as np

from common.passk import pass_at_k
from plan.diagnostics.why_flat.evalbins import ARMS, BINS, N_PROBLEMS, bin_of, counts, load_arm, mean_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="outputs/8x/outputs/eval")
    a = ap.parse_args()
    print("sensitivity d pass@k / d p at p:", {p: {k: round(k * (1 - p) ** (k - 1), 2) for k in (1, 8, 32)}
                                               for p in (0.01, 0.03, 0.1, 0.3, 0.5)})
    for ds in ("minif2f",):
        base = load_arm(a.eval_dir, "base", ds)
        cb = counts(base)
        n_all = N_PROBLEMS[ds]
        dist_b = {p: len({x["proof"] for x in v}) for p, v in base.items()}
        arm_level = []
        print(f"\n{ds}: distinct proofs per problem by base bin, base then each arm's change")
        print("bin     ", " ".join(f"{lo:>3}-{hi:<3}" for lo, hi in BINS))
        print("base    ", " ".join(f"{np.mean([dist_b[p] for p in cb if bin_of(cb[p][1]) == i]):7.1f}" for i in range(len(BINS))))
        for arm in ARMS:
            by_p = load_arm(a.eval_dir, arm, ds)
            c = counts(by_p)
            dist = {p: len({x["proof"] for x in v}) for p, v in by_p.items()}
            row = [np.mean([dist[p] - dist_b[p] for p in cb if bin_of(cb[p][1]) == i]) for i in range(len(BINS))]
            print(f"{arm:8s}", " ".join(f"{x:+7.1f}" for x in row), f"| pass@32 {mean_pass(c, 32, n_all):.2f}")
            arm_level.append((np.mean(list(dist.values())), mean_pass(c, 32, n_all)))
        x, y = np.array(arm_level).T
        print(f"arm-level corr(distinct, pass@32) over {len(x)} arms: {np.corrcoef(x, y)[0, 1]:+.2f} "
              f"(pass@32 paired-CI half-width is ~1.0 pp, the whole spread is {y.max() - y.min():.2f} pp)")
        # does diversity on never-solved problems predict anything? compare the two seeds of the same method
        never = [p for p in cb if cb[p][1] == 0]
        for pair in (("pvrl_s0", "pvrl_s1"), ("ours_s0", "ours_s1"), ("grpo_s0", "grpo_s1")):
            d = [np.mean([len({x["proof"] for x in load_arm(a.eval_dir, arm, ds)[p]}) for p in never]) for arm in pair]
            print(f"  distinct proofs on the {len(never)} never-solved problems: {pair[0]} {d[0]:.1f} {pair[1]} {d[1]:.1f} "
                  f"(base {np.mean([dist_b[p] for p in never]):.1f})")


if __name__ == "__main__":
    main()
