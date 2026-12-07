"""Re-verifies recent real rollouts of a run through one Lean server and counts crashes, so a pool can be checked
with the run's own proofs (and their header loads) before a run is pointed at it.

    python -m hard.relay_test --run /data/runs/hard_s0 --train /data/datasets/train_hard.jsonl --server 127.0.0.1:50052 --n 200
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import time

from common.code import build_code, cut_proof, split_prompt
from common.data import load_jsonl
from common.types import Rollout
from common.verifier_server import RemoteVerifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    probs = {r["id"]: r for r in load_jsonl(a.train)}
    jobs = []
    for p in sorted(glob.glob(f"{a.run}/rollouts/step_*.jsonl.gz"))[::-1]:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                pr = probs[r["problem_id"]]
                h, st = split_prompt(pr["prompt"])
                jobs.append(build_code(Rollout(r["problem_id"], st, pr["prompt"], r["completion"], header=h),
                                       cut_proof(r["completion"])))
        if len(jobs) >= a.n:
            break
    jobs = jobs[:a.n]
    t0 = time.time()
    res = RemoteVerifier(a.server, max_wait=60).verify_many([c for c, _ in jobs], 60.0, True, [o for _, o in jobs])
    crashes = collections.Counter(r.reason[:60] for r in res if r.crashed)
    print(json.dumps({"n": len(res), "passed": sum(r.passed for r in res), "timed_out": sum(r.timed_out for r in res),
                      "crashed": sum(r.crashed for r in res), "crash_reasons": crashes, "seconds": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
