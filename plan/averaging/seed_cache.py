"""Copies verdicts the 8x eval already has for identical proof codes into a variant's verify cache,
so eval_verify only sends Lean the codes nobody verified yet. The 8x results table shares verdicts
across models by code in the same way (collect_results.verdicts), and every 8x verdict used 60 s.

    python -m plan.averaging.seed_cache --samples X_minif2f.jsonl.gz --out verify_X.jsonl --from DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from common.launch.collect_results import read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="src", required=True)
    a = ap.parse_args()
    want = {s["code"] for s in read(a.samples)}
    have = {r["code"] for r in read(a.out)} if os.path.exists(a.out) else set()
    rows = {}
    for p in glob.glob(f"{a.src}/verify_*.jsonl"):
        for r in read(p):
            if r["code"] in want and r["code"] not in have:
                rows[r["code"]] = r
    with open(a.out, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values())
    print(f"{len(want)} distinct codes, {len(have)} already cached, {len(rows)} copied from {a.src}")


if __name__ == "__main__":
    main()
