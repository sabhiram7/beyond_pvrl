"""Scores the CoT eval: strict MiniF2F-test pass@1/8/32/64 for each model with CoT and non-CoT prompts, and paired
bootstrap 95% CIs for CoT vs non-CoT per model and for each trained model vs base under CoT.

    python -m plan.diagnostics.cot_eval.score <cot_dir> <8x_eval_dir> <strategy_dir>
"""
from __future__ import annotations

import glob
import json
import sys

from common.launch.collect_results import counts, read
from common.passk import mean_pass, paired_bootstrap, per_problem

KS = (1, 8, 32, 64)
TRAINED = ("step_00200", "pvrl_s0")


def verdicts(paths):
    return {r["code"]: r["passed"] for p in paths for r in read(p)}


def runs(cot, e8, strat):
    e8v = verdicts(glob.glob(f"{e8}/verify_*.jsonl"))
    out = {
        "base": counts(read(f"{e8}/base_minif2f.jsonl.gz"), e8v),
        "pvrl_s0": counts(read(f"{e8}/pvrl_s0_minif2f.jsonl.gz"), e8v),
        "step_00200": counts(read(f"{strat}/step_00200_minif2f.jsonl.gz"),
                             verdicts(glob.glob(f"{strat}/verify_step_00200_[ab].jsonl"))),
    }
    for m, f in (("base", "base"), ("step_00200", "step_00200"), ("pvrl_s0", "pvrl_s0_416")):
        if glob.glob(f"{cot}/{f}_minif2f.jsonl.gz"):
            out[f"{m}_cot"] = counts(read(f"{cot}/{f}_minif2f.jsonl.gz"),
                                     verdicts(glob.glob(f"{cot}/verify_{f}_[ab].jsonl")))
    return out


def diff(a, b, problems):
    res = {}
    for k in KS:
        d = paired_bootstrap(per_problem(a, k), per_problem(b, k), problems)
        res[f"pass@{k}"] = [round(100 * d[x], 2) for x in ("diff", "lo", "hi")]
    return res


def main(cot, e8, strat):
    cts = runs(cot, e8, strat)
    problems = sorted({p for c in cts.values() for p in c})
    problems += [f"__missing_{i}" for i in range(244 - len(problems))]
    out = {"verified": {m: sum(v[0] for v in c.values()) for m, c in cts.items()}}
    for m, c in cts.items():
        out[m] = {f"pass@{k}": round(100 * mean_pass(c, k, problems), 2) for k in KS}
    for m in ("base",) + TRAINED:
        if f"{m}_cot" in cts:
            out[f"{m}_cot_vs_noncot"] = diff(cts[f"{m}_cot"], cts[m], problems)
    for m in TRAINED:
        if f"{m}_cot" in cts and "base_cot" in cts:
            out[f"{m}_cot_vs_base_cot"] = diff(cts[f"{m}_cot"], cts["base_cot"], problems)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
