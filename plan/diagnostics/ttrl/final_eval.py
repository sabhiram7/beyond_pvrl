"""Scores the final TTRL model's plain-sampling eval (strict pass@1/8/32/64) and compares it, paired with bootstrap 95%
CIs, against reference models whose samples and verdicts are given as name=samples.gz:verify1.jsonl,verify2.jsonl.

    python -m plan.diagnostics.ttrl.final_eval --problems 244 --new S.gz --new_verify V1 V2 \
        --ref base=base_minif2f.jsonl.gz:verify_base.jsonl --ref s200=step_00200_minif2f.jsonl.gz:va.jsonl,vb.jsonl
"""
from __future__ import annotations

import argparse
import json

from common.launch.collect_results import counts, read
from common.passk import mean_pass, paired_bootstrap, per_problem

KS = (1, 8, 32, 64)


def verdicts(paths):
    out = {}
    for p in paths:
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[r["code"]] = r["passed"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--new_verify", nargs="+", required=True)
    ap.add_argument("--ref", action="append", default=[])
    a = ap.parse_args()
    cts = {"new": counts(read(a.new), verdicts(a.new_verify))}
    for spec in a.ref:
        name, rest = spec.split("=", 1)
        samples, ver = rest.split(":", 1)
        cts[name] = counts(read(samples), verdicts(ver.split(",")))
    problems = sorted({p for c in cts.values() for p in c})
    problems += [f"__missing_{i}" for i in range(a.problems - len(problems))]
    out = {"verified": {m: sum(v[0] for v in c.values()) for m, c in cts.items()}}
    for m, c in cts.items():
        out[m] = {f"pass@{k}": round(100 * mean_pass(c, k, problems), 2) for k in KS}
    for ref in cts:
        if ref == "new":
            continue
        out[f"new_vs_{ref}"] = {}
        for k in KS:
            b = paired_bootstrap(per_problem(cts["new"], k), per_problem(cts[ref], k), problems)
            out[f"new_vs_{ref}"][f"pass@{k}"] = [round(100 * b[x], 2) for x in ("diff", "lo", "hi")]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
