"""Sanity checks on a built training set: prompt format, unique ids and statements, rate band, topic mix, and a fresh
leakage pass against MiniF2F-test and ProofNet-test at the given shingle threshold. Prints problems and a summary.

    python -m hard.check_set --set train_hard.jsonl --ds ds --stp stp_assets
"""
from __future__ import annotations

import argparse
import collections
import json
import re

import numpy as np

from common.code import PREFIX, split_prompt, theorem_name
from common.data import load_jsonl
from hard import leakage
from hard.build_candidates import test_statements
from hard.sources import TRAIN_HEADER


def problems(rows: list[dict], index) -> collections.Counter:
    bad = collections.Counter()
    seen_ids, seen_stmt = set(), set()
    for r in rows:
        h, st = split_prompt(r["prompt"])
        if not r["prompt"].startswith(PREFIX + TRAIN_HEADER) or h != TRAIN_HEADER:
            bad["header"] += 1
        if not re.search(r":=\s*by$", st):
            bad["statement_end"] += 1
        if "sorry" in st:
            bad["sorry"] += 1
        if not st.startswith(("theorem", "lemma")) or not theorem_name(st):
            bad["not_theorem"] += 1
        if r["id"] in seen_ids:
            bad["dup_id"] += 1
        key = leakage.bag_key(st)
        if key in seen_stmt:
            bad["dup_statement"] += 1
        seen_ids.add(r["id"])
        seen_stmt.add(key)
        rule = index.rule(st)
        if rule:
            bad[f"leak_{rule}"] += 1
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--stp", required=True)
    ap.add_argument("--jaccard", type=float, default=0.55)
    a = ap.parse_args()
    rows = load_jsonl(a.set)
    index = leakage.Index(test_statements(a.ds, a.stp), jaccard=a.jaccard)
    print("problems", dict(problems(rows, index)))
    rate = np.array([r["rate"] for r in rows if r.get("rate") is not None])
    print("n", len(rows), "source", dict(collections.Counter(r["source"] for r in rows)))
    print("class", dict(collections.Counter(r["class"] for r in rows)), "tier", dict(collections.Counter(r["tier"] for r in rows)))
    print("rate quantiles 0/.1/.5/.9/1", [round(float(x), 3) for x in np.quantile(rate, [0, .1, .5, .9, 1])], "mean", round(float(rate.mean()), 3))
    print("longest statement chars", max(len(split_prompt(r["prompt"])[1]) for r in rows))


if __name__ == "__main__":
    main()
