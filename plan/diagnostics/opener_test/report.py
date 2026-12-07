"""Summarises the opener test: problems solved with forced openers against free sampling at the same budget,
the per-problem odds ratio of the best opener cell against the free rate (with a null from random 16-sample
cells of the free samples, which shows how much of the ratio is just picking the max of 24 cells), which
openers produce the passes, unlocks by problem type, and one passing proof per unlocked problem.
Only verified samples count, so it can run on a partial verify file.

    python -m plan.diagnostics.opener_test.report --problems problems.jsonl --samples shard*.jsonl.gz \
        --verify verify.jsonl [verify_local.jsonl] --free_samples ceiling/*.jsonl.gz --free_verify verify_ceiling.jsonl --out report.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re

import numpy as np

from common.passk import pass_at_k
from plan.repair.io import read

CELL = 16


def verdicts(path: str) -> dict[str, bool]:
    """Skips a torn last line, since the verify files are read while a verifier is still appending."""
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[r["code"]] = bool(r["passed"])
    return out


def outcomes(paths, ver, keep=lambda r: True):
    out = collections.defaultdict(list)
    for p in paths:
        for r in read(p):
            if keep(r) and r["code"] in ver:
                out[(r["problem_id"], r.get("opener", "free"), r.get("style", "free"))].append(
                    (r["k"], ver[r["code"]], r["code"][r["proof_offset"]:]))
    return out


PRIOR = (0.039, 42.0)


def odds(c: int, n: int) -> float:
    """Posterior-mean odds under the beta prior fitted to the 106 zero problems in ceiling_test.md, so a
    0/16 cell and a 1/1024 free rate come out about equal instead of a 0.5 pseudo-count inflating the cell."""
    p = (c + PRIOR[0]) / (n + PRIOR[0] + PRIOR[1])
    return p / (1 - p)


def category(pid: str) -> str:
    m = re.match(r"(mathd_algebra|mathd_numbertheory|amc12|aime|imo|induction|algebra|numbertheory)", pid)
    return m.group(1) if m else "other"


def best_cell(cells: dict) -> tuple[str, int, int]:
    return max(((k, sum(x[1] for x in v), len(v)) for k, v in cells.items() if v), key=lambda t: (t[1] / t[2], t[2]))


def null_best(free: list[bool], n_cells: int, rng) -> tuple[int, int]:
    xs = free[:]
    rng.shuffle(xs)
    size = min(CELL, len(xs))
    groups = [xs[i * size:(i + 1) * size] for i in range(max(1, min(n_cells, len(xs) // max(size, 1))))]
    return max((sum(g), len(g)) for g in groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--verify", nargs="+", required=True)
    ap.add_argument("--free_samples", nargs="+", required=True)
    ap.add_argument("--free_verify", required=True)
    ap.add_argument("--null_reps", type=int, default=200)
    ap.add_argument("--proofs_out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = {r["id"]: r for r in read(a.problems)}
    forced = outcomes(a.samples, {c: v for p in a.verify for c, v in verdicts(p).items()})
    ceil = outcomes(a.free_samples, verdicts(a.free_verify), lambda r: r["problem_id"] in probs)

    per = {}
    for pid, p in probs.items():
        cells = {f"{o}/{s}": v for (q, o, s), v in forced.items() if q == pid and o != "free"}
        free = ceil.get((pid, "free", "free")) if p["base_c"] == 0 else forced.get((pid, "free", "free"))
        free = [x[1] for x in sorted(free or [])]
        per[pid] = {"cells": {k: (sum(x[1] for x in v), len(v)) for k, v in cells.items()},
                    "free_c": sum(free), "free_n": len(free), "free": free,
                    "passing": {k: [x[2] for x in v if x[1]] for k, v in cells.items()}}

    def forced_solved(pid, style=None):
        return any(c > 0 for k, (c, n) in per[pid]["cells"].items() if style is None or k.endswith("/" + style))

    def forced_n(pid, style=None):
        return sum(n for k, (c, n) in per[pid]["cells"].items() if style is None or k.endswith("/" + style))

    def free_expect(pid, k):
        d = per[pid]
        return pass_at_k(d["free_n"], d["free_c"], k) if d["free_n"] >= k else float("nan")

    groups = {"base0": [p for p in per if probs[p]["base_c"] == 0], "base1to3": [p for p in per if probs[p]["base_c"] > 0]}
    budget = {}
    for g, pids in groups.items():
        for style in (None, "prefix", "comment"):
            k = int(np.median([forced_n(pid, style) for pid in pids]))
            ex = [free_expect(pid, k) for pid in pids]
            budget[f"{g}/{style or 'both'}"] = {
                "problems": len(pids), "forced_samples_per_problem_median": k,
                "forced_solved": sum(forced_solved(pid, style) for pid in pids),
                "free_expected_solved_at_same_k": round(float(np.nansum(ex)), 2),
                "free_problems_with_too_few_samples": int(np.isnan(ex).sum())}
    free_any = {pid for pid, d in per.items() if d["free_c"] > 0}
    solved_forced = {pid for pid in per if forced_solved(pid)}

    rng = random.Random(0)
    support = sorted(solved_forced | free_any)
    rows, null_meds = [], []
    for pid in support:
        d = per[pid]
        cell, cb, nb = best_cell({k: [(0, True)] * c + [(0, False)] * (n - c) for k, (c, n) in d["cells"].items()})
        cell = cell if cb else "none"
        rows.append({"id": pid, "base_c": probs[pid]["base_c"], "best_cell": cell, "best_c": cb, "best_n": nb,
                     "free_c": d["free_c"], "free_n": d["free_n"],
                     "or": round(odds(cb, nb) / odds(d["free_c"], d["free_n"]), 2),
                     "forced_c": sum(c for c, n in d["cells"].values()), "forced_n": forced_n(pid)})
    for _ in range(a.null_reps):
        ors = []
        for pid in support:
            d = per[pid]
            cb, nb = null_best(d["free"], len(d["cells"]) or 24, rng)
            ors.append(odds(cb, nb) / odds(d["free_c"], d["free_n"]))
        null_meds.append(float(np.median(ors)))

    op = collections.defaultdict(lambda: {"passes": 0, "samples": 0, "problems": set(), "unlocks": set(), "best": 0})
    for pid, d in per.items():
        for k, (c, n) in d["cells"].items():
            for key in (k, k.split("/")[0]):
                op[key]["passes"] += c
                op[key]["samples"] += n
                if c:
                    op[key]["problems"].add(pid)
                    if d["free_c"] == 0:
                        op[key]["unlocks"].add(pid)
    for r in rows:
        if r["best_cell"] != "none":
            op[r["best_cell"]]["best"] += 1
    openers = sorted(({"cell": k, "passes": v["passes"], "samples": v["samples"], "problems": len(v["problems"]),
                       "unlocks": sorted(v["unlocks"]), "best_for": v["best"]} for k, v in op.items()),
                     key=lambda x: (-len(x["unlocks"]), -x["problems"], -x["passes"]))

    unlocked = sorted(solved_forced - free_any)
    lost = sorted(free_any - solved_forced)
    cats = collections.defaultdict(lambda: collections.Counter())
    for pid in per:
        c = category(pid)
        cats[c]["problems"] += 1
        cats[c]["forced_solved"] += pid in solved_forced
        cats[c]["free_solved"] += pid in free_any
        cats[c]["unlocked"] += pid in unlocked

    ors = [r["or"] for r in rows]
    rep = {"problems": len(per), "verified_forced_samples": sum(forced_n(pid) for pid in per),
           "budget": budget, "free_solved_full": len(free_any), "forced_solved": len(solved_forced),
           "unlocked_vs_free_full": unlocked, "free_only": lost,
           "odds_ratio": {"support_problems": len(rows), "median": float(np.median(ors)) if ors else None,
                          "median_base0": float(np.median([r["or"] for r in rows if r["base_c"] == 0] or [np.nan])),
                          "median_base1to3": float(np.median([r["or"] for r in rows if r["base_c"] > 0] or [np.nan])),
                          "null_median_mean": float(np.mean(null_meds)) if null_meds else None,
                          "null_median_95": float(np.percentile(null_meds, 95)) if null_meds else None},
           "per_problem": sorted(rows, key=lambda r: -r["or"]), "openers": openers,
           "categories": {k: dict(v) for k, v in sorted(cats.items())}}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("problems", "verified_forced_samples", "budget", "free_solved_full",
                                          "forced_solved", "unlocked_vs_free_full", "free_only", "odds_ratio")}, indent=1))
    for r in rep["per_problem"]:
        print(f"  {r['id']:55s} base {r['base_c']} best {r['best_cell']:26s} {r['best_c']}/{r['best_n']}  "
              f"forced {r['forced_c']}/{r['forced_n']}  free {r['free_c']}/{r['free_n']}  OR {r['or']}")
    for o in openers[:30]:
        print(f"  {o['cell']:26s} passes {o['passes']:4d}/{o['samples']:5d} problems {o['problems']:3d} "
              f"unlocks {len(o['unlocks'])} best {o['best_for']}")
    print(json.dumps(rep["categories"]))
    if a.proofs_out:
        with open(a.proofs_out, "w") as f:
            for pid in sorted(solved_forced):
                for k, ps in per[pid]["passing"].items():
                    if ps:
                        f.write(f"===== {pid} {k} (free {per[pid]['free_c']}/{per[pid]['free_n']})\n{ps[0]}\n")
                        break


if __name__ == "__main__":
    main()
