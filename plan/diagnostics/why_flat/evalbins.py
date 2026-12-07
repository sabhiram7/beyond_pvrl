"""Where the eval numbers moved: per-problem pass counts of every arm against the base, split by how
hard the base finds the problem, plus newly solved / lost problems, the union of all arms, proof
diversity against pass counts, and how many base passes need more than the training Lean timeout.

    python -m plan.diagnostics.why_flat.evalbins --eval_dir outputs/8x/outputs/eval
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re

import numpy as np

from common.passk import pass_at_k

ARMS = ["pvrl_s0", "pvrl_s1", "grpo_s0", "grpo_s1", "grpotok_s0", "ours_s0", "ours_s1", "randfork_s0"]
N_PROBLEMS = {"minif2f": 244, "proofnet": 186}
BINS = [(0, 0), (1, 3), (4, 15), (16, 47), (48, 63), (64, 64)]
WS = re.compile(r"\s+")


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_arm(eval_dir: str, arm: str, ds: str):
    ver = {r["code"]: r for r in read(f"{eval_dir}/verify_{arm}.jsonl")}
    rows = read(f"{eval_dir}/{arm}_{ds}.jsonl.gz")
    by_p = collections.defaultdict(list)
    for r in rows:
        v = ver.get(r["code"], {})
        by_p[r["problem_id"]].append({"ok": bool(v.get("passed")), "sec": float(v.get("seconds", 0.0)),
                                      "timed_out": bool(v.get("timed_out")), "proof": WS.sub(" ", r["completion"]).strip(),
                                      "n_tokens": r.get("n_tokens", 0)})
    return by_p


def counts(by_p):
    return {p: (len(v), sum(x["ok"] for x in v)) for p, v in by_p.items()}


def mean_pass(cnt, k, n_all):
    return 100 * sum(pass_at_k(n, c, k) for n, c in cnt.values()) / n_all


def bin_of(c):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= c <= hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="outputs/8x/outputs/eval")
    ap.add_argument("--datasets", nargs="+", default=["minif2f", "proofnet"])
    a = ap.parse_args()
    for ds in a.datasets:
        n_all = N_PROBLEMS[ds]
        base = load_arm(a.eval_dir, "base", ds)
        cb = counts(base)
        print(f"\n===== {ds}: {len(cb)} problems with samples, {n_all} counted")
        bins_n = collections.Counter(bin_of(c) for _, c in cb.values())
        print("base c/64 bins:", {BINS[i]: bins_n[i] for i in range(len(BINS))})
        print(f"base pass@1 {mean_pass(cb, 1, n_all):.2f} pass@32 {mean_pass(cb, 32, n_all):.2f} pass@64 {mean_pass(cb, 64, n_all):.2f}")
        slow = [x for v in base.values() for x in v if x["ok"] and x["sec"] > 15]
        allp = [x for v in base.values() for x in v if x["ok"]]
        print(f"base passes needing >15 s Lean: {len(slow)}/{len(allp)} = {100 * len(slow) / len(allp):.1f}%")
        slow_by_bin = collections.Counter(bin_of(cb[p][1]) for p, v in base.items() for x in v if x["ok"] and x["sec"] > 15)
        pass_by_bin = collections.Counter(bin_of(cb[p][1]) for p, v in base.items() for x in v if x["ok"])
        print("  share of passes >15 s by base bin:", {BINS[i]: f"{slow_by_bin[i]}/{pass_by_bin[i]}" for i in range(len(BINS))})
        only_slow = [p for p, v in base.items() if cb[p][1] > 0 and all(x["sec"] > 15 for x in v if x["ok"])]
        print(f"  problems whose base passes are ALL >15 s: {len(only_slow)} {only_slow[:12]}")
        union_solved = {p for p, (n, c) in cb.items() if c > 0}
        print("\narm        pass@1  pass@32 pass@64 | d@1 by base bin " + " ".join(f"{lo}-{hi}" for lo, hi in BINS)
              + " | d@32 by bin | new/lost@64 | distinct/problem | distinct passing")
        dist_b = {p: len({x["proof"] for x in v}) for p, v in base.items()}
        for arm in ARMS:
            try:
                by_p = load_arm(a.eval_dir, arm, ds)
            except FileNotFoundError:
                continue
            c = counts(by_p)
            union_solved |= {p for p, (n, cc) in c.items() if cc > 0}
            d1 = collections.defaultdict(float)
            d32 = collections.defaultdict(float)
            for p in cb:
                if p not in c:
                    continue
                b = bin_of(cb[p][1])
                d1[b] += 100 * (pass_at_k(*c[p], 1) - pass_at_k(*cb[p], 1)) / n_all
                d32[b] += 100 * (pass_at_k(*c[p], 32) - pass_at_k(*cb[p], 32)) / n_all
            new = [p for p in cb if cb[p][1] == 0 and c.get(p, (0, 0))[1] > 0]
            lost = [p for p in cb if cb[p][1] > 0 and c.get(p, (0, 1))[1] == 0]
            dist = {p: len({x["proof"] for x in v}) for p, v in by_p.items()}
            dist_pass = np.mean([len({x["proof"] for x in v if x["ok"]}) for v in by_p.values()])
            dist_pass_b = np.mean([len({x["proof"] for x in v if x["ok"]}) for v in base.values()])
            # refutation test: per-problem change in distinct proofs vs change in pass@32
            dd = np.array([dist[p] - dist_b[p] for p in cb if p in dist])
            d32p = np.array([pass_at_k(*c[p], 32) - pass_at_k(*cb[p], 32) for p in cb if p in dist])
            mid = np.array([0 < cb[p][1] < 64 for p in cb if p in dist])
            r_all = np.corrcoef(dd, d32p)[0, 1] if dd.std() > 0 and d32p.std() > 0 else float("nan")
            r_mid = np.corrcoef(dd[mid], d32p[mid])[0, 1] if mid.sum() > 2 else float("nan")
            print(f"{arm:10s} {mean_pass(c, 1, n_all):6.2f} {mean_pass(c, 32, n_all):7.2f} {mean_pass(c, 64, n_all):7.2f} | "
                  + " ".join(f"{d1[i]:+5.2f}" for i in range(len(BINS))) + " | "
                  + " ".join(f"{d32[i]:+5.2f}" for i in range(len(BINS)))
                  + f" | {len(new)}/{len(lost)} | {np.mean(list(dist.values())):.1f} vs base {np.mean(list(dist_b.values())):.1f}"
                  + f" | {dist_pass:.1f} vs {dist_pass_b:.1f} | corr(dDistinct,d@32) all {r_all:+.2f} mid {r_mid:+.2f}"
                  + f" (new: {new[:6]}, lost: {lost[:6]})")
        print(f"union of problems solved by any arm or base at n=64: {len(union_solved)} / {n_all} "
              f"= {100 * len(union_solved) / n_all:.1f}% (base alone {sum(c > 0 for _, c in cb.values())})")


if __name__ == "__main__":
    main()
