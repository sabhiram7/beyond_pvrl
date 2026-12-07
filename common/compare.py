"""Scores the three models on MiniF2F-test and ProofNet-test and compares ours with the base and with PVRL.
Reads what scripts/eval.sh writes: <eval>/<model>_<dataset>.jsonl.gz (samples) and <eval>/verify_<model>.jsonl
(strict verdicts). Prints the score table and the paired bootstrap 95% CIs of ours - base and ours - PVRL.

    python -m common.compare /data/outputs/eval [--models base pvrl ours]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json

from common.score import mean_score, paired_bootstrap, per_problem, problem_keys

DATASETS = {"minif2f": 244, "proofnet": 186}


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def verdicts(path) -> dict[str, bool]:
    """code -> strict verdict. Skips a torn last line of a cache that is still being written."""
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[r["code"]] = r["passed"]
    return out


def counts(samples, passed) -> dict[str, tuple[int, int]]:
    """problem -> (verified samples, passing samples); samples without a verdict are left out."""
    c = collections.defaultdict(lambda: [0, 0])
    for key, s in zip(problem_keys(samples), samples):
        if s["code"] in passed:
            c[key][0] += 1
            c[key][1] += int(passed[s["code"]])
    return {p: tuple(v) for p, v in c.items()}


def compare(cts: dict[str, dict], n_problems: int, ours: str, refs: list[str]) -> dict:
    problems = sorted({p for c in cts.values() for p in c})
    problems += [f"__missing_{i}" for i in range(n_problems - len(problems))]
    out = {"score": {m: round(100 * mean_score(c, problems), 2) for m, c in cts.items()},
           "verified": {m: sum(v[0] for v in c.values()) for m, c in cts.items()}}
    for ref in refs:
        b = paired_bootstrap(per_problem(cts[ours]), per_problem(cts[ref]), problems)
        out[f"{ours}-{ref}"] = [round(100 * b[x], 2) for x in ("diff", "lo", "hi")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--models", nargs=3, default=["base", "pvrl", "ours"], metavar=("BASE", "PVRL", "OURS"))
    a = ap.parse_args()
    *refs, ours = a.models
    res = {}
    for ds, n in DATASETS.items():
        cts = {m: counts(read(f"{a.eval_dir}/{m}_{ds}.jsonl.gz"), verdicts(f"{a.eval_dir}/verify_{m}.jsonl"))
               for m in a.models}
        res[ds] = compare(cts, n, ours, refs)
    print("| model | " + " | ".join(DATASETS) + " |\n|---|" + "---|" * len(DATASETS))
    for m in a.models:
        print(f"| {m} | " + " | ".join(str(res[ds]["score"][m]) for ds in DATASETS) + " |")
    for ref in refs:
        print(f"{ours} - {ref}, 95% CI: " + ", ".join(f"{ds} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                                                    for ds in DATASETS for d, lo, hi in [res[ds][f"{ours}-{ref}"]]))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
