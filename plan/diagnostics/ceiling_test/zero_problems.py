"""Lists the MiniF2F-test problems the base never solves (strict pass) in its 64 eval samples, and
writes them as one id per line.

    python -m plan.diagnostics.ceiling_test.zero_problems --eval_dir <eval dir> --out zero_ids.txt
"""
from __future__ import annotations

import argparse

from plan.diagnostics.why_flat.evalbins import counts, load_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cnt = counts(load_arm(a.eval_dir, "base", "minif2f"))
    zero = sorted(p for p, (n, c) in cnt.items() if c == 0)
    print(f"{len(cnt)} problems with samples, {len(zero)} with 0 strict passes, n per problem {set(n for n, _ in cnt.values())}")
    with open(a.out, "w") as f:
        f.write("\n".join(zero) + "\n")


if __name__ == "__main__":
    main()
