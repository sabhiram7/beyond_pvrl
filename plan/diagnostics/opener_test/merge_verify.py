"""Merges the per-driver verify files into one, dropping crashed rows (Lean pool memory-cap kills and the
like) so that a final eval_verify pass over the samples with this file as --out re-verifies those codes.
Prints crash counts and any code whose non-crash verdicts disagree between files.

    python -m plan.diagnostics.opener_test.merge_verify --verify verify*.jsonl --out verify_all.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json

from plan.repair.io import write


def rows(path):
    for line in open(path):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep, crashed, reasons, disagree = {}, set(), collections.Counter(), 0
    for p in a.verify:
        for r in rows(p):
            if r["crashed"]:
                crashed.add(r["code"])
                reasons[r["reason"].split(";")[0][:40]] += 1
                continue
            old = keep.get(r["code"])
            if old is not None and old["passed"] != r["passed"]:
                disagree += 1
            keep.setdefault(r["code"], r)
    redo = crashed - keep.keys()
    print(f"{len(keep)} codes kept, {sum(reasons.values())} crash rows on {len(crashed)} codes "
          f"({len(redo)} with no clean verdict, to redo), {disagree} disagreements; {dict(reasons)}")
    write(a.out, keep.values())


if __name__ == "__main__":
    main()
