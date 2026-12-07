"""Picks training prompts by measured base pass rate, e.g. for the sign test (8 prompts the base
model solves about 1 time in 4), from verified samples written by eval_generate --fmt train.

    python -m common.pick_prompts --train T.jsonl --samples S.gz --results R.gz --rate 0.25 0.5 --k 8 --out sign8.jsonl
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--rate", type=float, nargs=2, default=[0.25, 0.5])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {json.loads(x)["code"]: json.loads(x) for x in gzip.open(a.results, "rt")}
    counts = collections.defaultdict(lambda: [0, 0])
    for x in gzip.open(a.samples, "rt"):
        s = json.loads(x)
        counts[s["problem_id"]][0] += 1
        counts[s["problem_id"]][1] += int(res[s["code"]]["passed"])
    ok = [p for p, (n, c) in counts.items() if a.rate[0] <= c / n <= a.rate[1]][: a.k]
    rows = {json.loads(x)["id"]: x for x in open(a.train)}
    with open(a.out, "w") as f:
        for p in ok:
            f.write(rows[p])
    print(f"picked {len(ok)} prompts with pass rate in {a.rate}")


if __name__ == "__main__":
    main()
