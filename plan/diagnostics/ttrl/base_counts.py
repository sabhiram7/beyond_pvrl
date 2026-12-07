"""Per-problem base pass counts for the TTRL comparison: free samples (the 8x base eval, n=64, pooled with the
ceiling test's 1,024 on the zero problems) and hinted samples with the strategy menu's five cells from the opener
test (16 per cell, low problems only). Writes {problem: {n, c, hn, hc}} plus the uniform base coverage curve.

    python -m plan.diagnostics.ttrl.base_counts --free S.gz ... --free_verify V.jsonl ... \
        --hinted H.gz ... --hinted_verify V.jsonl ... --out ttrl_base_counts.json
"""
from __future__ import annotations

import argparse
import collections
import json

from common.passk import pass_at_k
from plan.diagnostics.opener_test.report import verdicts
from plan.repair.io import read

MENU_CELLS = {("by_contra", "prefix"), ("interval_cases", "comment"), ("have_bound", "comment"),
              ("by_contra", "comment"), ("field_simp", "comment")}


def tally(paths, ver, keep=lambda r: True):
    out = collections.defaultdict(lambda: [0, 0])
    for p in paths:
        for r in read(p):
            if keep(r) and r["code"] in ver:
                out[r["problem_id"]][0] += 1
                out[r["problem_id"]][1] += int(ver[r["code"]])
    return out


def merged(paths) -> dict:
    out = {}
    for p in paths:
        out.update(verdicts(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", nargs="+", required=True)
    ap.add_argument("--free_verify", nargs="+", required=True)
    ap.add_argument("--hinted", nargs="*", default=[])
    ap.add_argument("--hinted_verify", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    free = tally(a.free, merged(a.free_verify))
    hint = tally(a.hinted, merged(a.hinted_verify), lambda r: (r.get("opener"), r.get("style")) in MENU_CELLS)
    base = {p: {"n": n, "c": c, **({"hn": hint[p][0], "hc": hint[p][1]} if p in hint else {})}
            for p, (n, c) in free.items()}
    json.dump(base, open(a.out, "w"), indent=0, sort_keys=True)
    n_min = min(v["n"] for v in base.values())
    print(f"{len(base)} problems, free n min {n_min}, {sum(v['c'] > 0 for v in base.values())} with a free pass, "
          f"{len(hint)} with hinted data ({sum(v[1] > 0 for v in hint.values())} with a hinted pass)")
    for k in (1, 8, 16, 32, 64, 128, 256, 512, 1024):
        print(k, round(sum(pass_at_k(v["n"], v["c"], k) if v["n"] >= k else 1 - (1 - v["c"] / v["n"]) ** k
                           for v in base.values()), 2))


if __name__ == "__main__":
    main()
