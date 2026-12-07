"""Pass-count bands (0, 1-3, 4-15, 16-47, 48-64 of 64) and pass@1/8/32/64 for one or more arms, each given as
name=samples.jsonl.gz:verify.jsonl[.gz]. Problems are keyed with common.passk.problem_keys; strict `passed` only.

    python -m plan.diagnostics.model_scout.bands --problems 244 stp=a.jsonl.gz:va.jsonl dsp2=b.jsonl.gz:vb.jsonl.gz
"""
from __future__ import annotations

import argparse
import collections
import json

from common.eval_verify import read
from common.passk import mean_pass, problem_keys

BANDS = [(0, 0), (1, 3), (4, 15), (16, 47), (48, 64)]


def counts(samples: str, verify: str) -> dict[str, tuple[int, int]]:
    ok = {r["code"]: r["passed"] for r in read(verify)}
    rows = read(samples)
    c = collections.defaultdict(lambda: [0, 0])
    for k, r in zip(problem_keys(rows), rows):
        c[k][0] += 1
        c[k][1] += int(ok.get(r["code"], False))
    return {k: tuple(v) for k, v in c.items()}


def band_of(n: int, s: int) -> tuple[int, int]:
    x = round(s * 64 / n)
    return next(b for b in BANDS if b[0] <= x <= b[1])


def summary(c: dict[str, tuple[int, int]], n_problems: int) -> dict:
    problems = sorted(c) + [f"__missing_{i}" for i in range(n_problems - len(c))]
    bands = collections.Counter(band_of(n, s) for n, s in c.values())
    out = {f"{lo}-{hi}": bands[(lo, hi)] + (n_problems - len(c) if lo == 0 else 0) for lo, hi in BANDS}
    out.update({f"pass@{k}": round(100 * mean_pass(c, k, problems), 1) for k in (1, 8, 32, 64)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, required=True)
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    cs = {}
    for arm in a.arms:
        name, paths = arm.split("=", 1)
        cs[name] = counts(*paths.split(":"))
        print(name, json.dumps(summary(cs[name], a.problems)))
    if len(cs) == 2:
        (na, ca), (nb, cb) = cs.items()
        cross = collections.Counter((band_of(*ca[k]), band_of(*cb[k])) for k in ca if k in cb)
        print(f"band transitions {na} -> {nb}:", {f"{x[0]}-{x[1]}>{y[0]}-{y[1]}": v for (x, y), v in sorted(cross.items())})


if __name__ == "__main__":
    main()
