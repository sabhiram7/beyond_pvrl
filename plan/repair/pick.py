"""Picks the pilot problems and the failed base proofs to repair.

Problems: MiniF2F-test problems the base solves 1..47 times in its 64 eval samples ("mid"), plus the
problems it never solves in 64 but solves at least once in the 1024-sample ceiling test ("rare").
Fresh-sample rates come from the 64 eval samples (mid) or the 1024 ceiling samples (rare).
With --never N, picks instead the problems with 0 passes in both, with N random parents each.
Parents are failed base eval samples that did not time out or crash, so they have a Lean error.

    python -m plan.repair.pick --eval_dir <8x eval> --ceiling_dir <ceiling_test> --out_dir <dir>
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random

from plan.repair.io import read, write

MID = (1, 47)
MAX_PARENTS_MID = 32


def fresh_stats(samples: list[dict], ver: dict) -> dict:
    out = collections.defaultdict(lambda: {"n": 0, "c": 0, "tokens": 0})
    for r in samples:
        d = out[r["problem_id"]]
        d["n"] += 1
        d["c"] += int(bool(ver.get(r["code"], {}).get("passed")))
        d["tokens"] += r.get("n_tokens", 0)
    return {p: {**d, "mean_tokens": d["tokens"] / d["n"]} for p, d in out.items()}


def is_parent(r: dict, ver: dict) -> bool:
    v = ver.get(r["code"], {})
    return bool(v) and not v.get("passed") and not v.get("timed_out") and not v.get("crashed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--ceiling_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--never", type=int, help="parents per never-solved problem; replaces the mid/rare set")
    a = ap.parse_args()
    base = read(f"{a.eval_dir}/base_minif2f.jsonl.gz")
    bver = {r["code"]: r for r in read(f"{a.eval_dir}/verify_base.jsonl")}
    b = fresh_stats(base, bver)
    ceil = [x for p in sorted(glob.glob(f"{a.ceiling_dir}/samples/*.jsonl.gz")) for x in read(p)]
    c = fresh_stats(ceil, {r["code"]: r for r in read(f"{a.ceiling_dir}/verify_ceiling.jsonl")})
    problems = {p: {"group": "mid", **d} for p, d in b.items() if MID[0] <= d["c"] <= MID[1]}
    problems |= {p: {"group": "rare", **d, "base64": b[p]} for p, d in c.items() if d["c"] > 0 and b[p]["c"] == 0}
    if a.never:
        problems = {p: {"group": "never", **d, "base64": b[p]} for p, d in c.items() if d["c"] == 0}
    cap = a.never or MAX_PARENTS_MID
    rng = random.Random(a.seed)
    parents = []
    for p, d in sorted(problems.items()):
        fails = [r for r in base if r["problem_id"] == p and is_parent(r, bver)]
        if d["group"] != "rare" and len(fails) > cap:
            fails = rng.sample(fails, cap)
        d["parents"] = len(fails)
        parents += [{k: r[k] for k in ("problem_id", "k", "completion", "code", "proof_offset", "n_tokens")} for r in fails]
    with open(f"{a.out_dir}/problems.json", "w") as f:
        json.dump(problems, f, indent=1)
    write(f"{a.out_dir}/parents.jsonl", parents)
    g = collections.Counter(d["group"] for d in problems.values())
    print(f"{dict(g)} problems, {len(parents)} parents")


if __name__ == "__main__":
    main()
