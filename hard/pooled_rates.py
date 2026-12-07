"""Pools training rollouts on the 10k STP prompts by prompt: how often each prompt passed across every run
under --runs, and the Lean seconds and timeouts of those samples. Forks are skipped. Writes one json per
prompt, plus overall timing numbers by pass-rate bin to stdout.

    python -m hard.pooled_rates --runs <dir with run dirs> --out pooled.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def read_run(run: str) -> list[tuple]:
    out = []
    for p in sorted(glob.glob(f"{run}/rollouts/step_*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                v = r.get("verify") or {}
                out.append((r["problem_id"], bool(v.get("passed")), bool(v.get("timed_out")),
                            float(v.get("seconds") or 0.0), r["n_tokens"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = sorted(d for d in glob.glob(f"{a.runs}/*") if os.path.isdir(f"{d}/rollouts"))
    with ProcessPoolExecutor(8) as ex:
        rows = [x for r in ex.map(read_run, runs) for x in r]
    per = collections.defaultdict(lambda: [0, 0, 0, 0.0])
    for pid, ok, to, sec, _ in rows:
        p = per[pid]
        p[0] += 1
        p[1] += ok
        p[2] += to
        p[3] += sec
    with open(a.out, "w") as f:
        for pid, (n, ok, to, sec) in per.items():
            f.write(json.dumps({"id": pid, "n": n, "passes": ok, "timeouts": to, "seconds": round(sec, 2)}) + "\n")
    bins = [(0, 0), (1e-9, .03), (.03, .1), (.1, .25), (.25, .75), (.75, 1.0)]
    print("rate bin | prompts | samples | timeout | mean Lean s")
    for lo, hi in bins:
        sel = [p for p in per.values() if lo <= p[1] / p[0] <= hi]
        n = sum(p[0] for p in sel) or 1
        print(f"{lo:.2f}-{hi:.2f} | {len(sel)} | {n} | {sum(p[2] for p in sel) / n:.3f} | {sum(p[3] for p in sel) / n:.2f}")
    print("tokens mean", float(np.mean([r[4] for r in rows])), "rows", len(rows))


if __name__ == "__main__":
    main()
