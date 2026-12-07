"""Scores a DeepSeek-Prover-V2 eval (strict pass@1/8/32/64) against the base model's scout samples, paired by problem
with bootstrap 95% CIs on the difference.

    python -m common.launch.dsp_score <n_problems> <base.jsonl.gz> <base_verify> <new.jsonl.gz> <new_verify> [...]
"""
from __future__ import annotations

import json
import sys

from common.launch.collect_results import counts, read
from common.passk import mean_pass, paired_bootstrap, per_problem

KS = (1, 8, 32, 64)


def verdicts(paths):
    return {r["code"]: r["passed"] for p in paths for r in read(p)}


def main(n_problems, base, base_verify, new, *new_verify):
    cts = {"base": counts(read(base), verdicts([base_verify])), "new": counts(read(new), verdicts(new_verify))}
    problems = sorted({p for c in cts.values() for p in c})
    problems += [f"__missing_{i}" for i in range(int(n_problems) - len(problems))]
    out = {"verified": {m: sum(v[0] for v in c.values()) for m, c in cts.items()}}
    for m, c in cts.items():
        out[m] = {f"pass@{k}": round(100 * mean_pass(c, k, problems), 2) for k in KS}
    out["new_vs_base"] = {}
    for k in KS:
        b = paired_bootstrap(per_problem(cts["new"], k), per_problem(cts["base"], k), problems)
        out["new_vs_base"][f"pass@{k}"] = [round(100 * b[x], 2) for x in ("diff", "lo", "hi")]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
