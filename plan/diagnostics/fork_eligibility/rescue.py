"""Go/no-go numbers for fork-at-the-certified-leaf: of the fork-eligible failures, how many does the
base policy rescue when restarted at the first failed claim (m samples, plan prefix fixed), and how
many all-fail problems do the forks solve, against m fresh whole-proof samples per all-fail problem.

    python -m plan.diagnostics.fork_eligibility.rescue --prompts gate/fork/prompts.jsonl \\
        --forks fork.jsonl.gz --control control.jsonl.gz --results results.jsonl --out rescue.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from common.eval_verify import read


def share(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--forks", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = {m["id"]: m for m in read(a.prompts)}
    ok = {r["code"]: r["passed"] for r in read(a.results)}
    passes = defaultdict(list)
    for s in read(a.forks):
        passes[s["problem_id"]].append(ok[s["code"]])
    ctrl = defaultdict(list)
    for s in read(a.control):
        ctrl[s["problem_id"]].append(ok[s["code"]])

    rows = [{**meta[i], "rescued": any(p), "frac": sum(p) / len(p)} for i, p in passes.items()]
    sel = lambda f: [r for r in rows if f(r)]
    rate = lambda rs: share(r["rescued"] for r in rs)
    af = sel(lambda r: r["all_fail_group"])
    first_af = {}
    for r in sorted(af, key=lambda r: r["idx"]):
        first_af.setdefault(r["problem_id"], r)
    solved_any = {r["problem_id"] for r in af if r["rescued"]}
    solved_first = {p for p, r in first_af.items() if r["rescued"]}
    solved_ctrl = {p for p, v in ctrl.items() if any(v)}
    out = {
        "eligible": len(rows), "m": len(next(iter(passes.values()))),
        "rescue_rate": rate(rows), "rescue_one_away": rate(sel(lambda r: r["n_unproved"] == 1)),
        "rescue_multi": rate(sel(lambda r: r["n_unproved"] > 1)),
        "rescue_all_fail_groups": rate(af), "rescue_mixed_groups": rate(sel(lambda r: not r["all_fail_group"])),
        "mean_pass_frac": round(sum(r["frac"] for r in rows) / len(rows), 4),
        "one_away_rescued": sum(r["rescued"] for r in rows if r["n_unproved"] == 1),
        "all_fail_problems": len(ctrl), "all_fail_problems_with_eligible": len(first_af),
        "newly_solved_by_forks_any": len(solved_any),
        "newly_solved_by_forks_matched": len(solved_first),
        "newly_solved_by_fresh_whole_samples": len(solved_ctrl),
        "solved_by_forks_not_fresh": len(solved_any - solved_ctrl),
        "solved_by_fresh_not_forks": len(solved_ctrl - solved_any),
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
