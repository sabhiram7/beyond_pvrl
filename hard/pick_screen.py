"""Draws the prompts to screen from the candidate list: every valid-split and Compfiles row, plus a Workbook
sample stratified to lean toward the benchmarks' topic mix, because the Workbook is mostly inequalities.

    python -m hard.pick_screen --cand candidates.jsonl --out screen.jsonl --n 12000
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from common.data import load_jsonl

WEIGHTS = {"number_theory": 0.30, "sum_seq_func": 0.22, "algebra_eq": 0.18, "trig_log_complex": 0.15, "inequality": 0.15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_chars", type=int, default=1200)
    a = ap.parse_args()
    rows = [r for r in load_jsonl(a.cand) if len(r["statement"]) <= a.max_chars]
    rng = np.random.default_rng(a.seed)
    always = [r for r in rows if not r["source"].startswith("lean_workbook")]
    by_class = collections.defaultdict(list)
    for r in rows:
        if r["source"].startswith("lean_workbook"):
            by_class[r["class"]].append(r)
    picked = list(always)
    room = a.n - len(always)
    for c, w in WEIGHTS.items():
        pool = by_class[c]
        take = min(len(pool), int(room * w))
        picked += [pool[i] for i in rng.permutation(len(pool))[:take]]
    order = rng.permutation(len(picked))
    with open(a.out, "w") as f:
        for i in order:
            f.write(json.dumps(picked[i], ensure_ascii=False) + "\n")
    print(collections.Counter(r["source"] for r in picked), collections.Counter(r["class"] for r in picked))


if __name__ == "__main__":
    main()
