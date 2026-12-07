"""Scores an interim strategy_s0 adapter on MiniF2F-test, or ProofNet-test with STRAT_DS=proofnet (strict pass@1/8/32/64) and compares it, paired
with bootstrap 95% CIs, against base, pvrl_s0 and ours_s0 from the 8x eval folder.

    python -m common.launch.strategy_interim <8x_eval_dir> <samples.jsonl.gz> <verify.jsonl> [<verify2.jsonl> ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys

from common.launch.collect_results import counts, read
from common.passk import mean_pass, paired_bootstrap, per_problem

DS = os.environ.get("STRAT_DS", "minif2f")
NP = {"minif2f": 244, "proofnet": 186}[DS]
KS = (1, 8, 32, 64)
REFS = ("base", "pvrl_s0", "ours_s0")


def verdicts(paths):
    return {r["code"]: r["passed"] for p in paths for r in read(p)}


def main(e8, samples, *verify):
    refs = {m: read(f"{e8}/{m}_{DS}.jsonl.gz") for m in REFS}
    ref_passed = verdicts(glob.glob(f"{e8}/verify_*.jsonl"))
    cts = {m: counts(s, ref_passed) for m, s in refs.items()}
    cts["new"] = counts(read(samples), verdicts(verify))
    problems = sorted({p for c in cts.values() for p in c})
    problems += [f"__missing_{i}" for i in range(NP - len(problems))]
    out = {"verified": {m: sum(v[0] for v in c.values()) for m, c in cts.items()}}
    for m, c in cts.items():
        out[m] = {f"pass@{k}": round(100 * mean_pass(c, k, problems), 2) for k in KS}
    for ref in REFS:
        out[f"new_vs_{ref}"] = {}
        for k in KS:
            b = paired_bootstrap(per_problem(cts["new"], k), per_problem(cts[ref], k), problems)
            out[f"new_vs_{ref}"][f"pass@{k}"] = [round(100 * b[x], 2) for x in ("diff", "lo", "hi")]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
