"""Times one fixed set of proofs on a pinned pool, to compare SMT siblings against separate cores. Prints mean
seconds per proof; run two copies at once under taskset, on different CPUs.

    taskset -c 10,74 python -m hard.bench_smt --bench bench_hard.jsonl --workers 2 --n 40
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common.verifier import Verifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.bench)]
    rows = [r for r in rows if 1.0 < r["seconds"] < 12.0 and not r["crashed"]][:a.n]
    v = Verifier(a.workers)
    t0 = time.time()
    res = v.verify_many([r["code"] for r in rows], 60.0, all_tactics=True)
    v.close()
    sec = np.array([r.seconds for r in res])
    print(f"{a.label} n {len(rows)} mean {sec.mean():.2f}s median {np.median(sec):.2f}s wall {time.time() - t0:.0f}s timeouts {sum(r.timed_out for r in res)}")
    print(json.dumps([round(float(x), 2) for x in sec]))


if __name__ == "__main__":
    main()
