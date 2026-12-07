"""Mean Lean seconds and timeout share per sample on the base's 60 s eval, by per-problem pass count, and
the same replayed at shorter caps. That gives the cost of a 60 s training timeout on hard prompts.

    python -m hard.eval_lean_cost /data3/venkatavks/arl_outputs/8x/outputs/eval/verify_base.jsonl
"""
from __future__ import annotations

import collections
import gzip
import json
import sys


def main():
    per = collections.defaultdict(list)
    for line in open(sys.argv[1]):
        r = json.loads(line)
        name = r["code"].split(":= by")[0]
        per[name].append((bool(r["passed"]), bool(r["timed_out"]), float(r["seconds"] or 0)))
    bins = [(0, 0), (1, 3), (4, 15), (16, 47), (48, 64)]
    print("base c | problems | samples | timeout@60 | mean s @60 | mean s @30 | mean s @15")
    for lo, hi in bins:
        sel = [s for p in per.values() if lo <= sum(x[0] for x in p) <= hi for s in p]
        n = len(sel) or 1
        cap = lambda c: sum(min(c, 60.0 if x[1] else x[2]) for x in sel) / n
        print(f"{lo}-{hi} | {sum(lo <= sum(x[0] for x in p) <= hi for p in per.values())} | {len(sel)} | "
              f"{sum(x[1] for x in sel) / n:.3f} | {cap(60):.2f} | {cap(30):.2f} | {cap(15):.2f}")


if __name__ == "__main__":
    main()
