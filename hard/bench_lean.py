"""Replays real training rollouts of hard prompts through the verifier at a 60 s cap, and reports seconds
per sample, timeouts at shorter caps, and memory per REPL on the single training header. Pin it with
taskset to compare SMT siblings against separate cores.

    python -m hard.bench_lean --pooled pooled.jsonl --train train_10k.jsonl --run <run_dir> --n 200 --workers 4 --out b.jsonl
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import threading
import time

import numpy as np

from common.code import build_code, cut_proof, split_prompt
from common.types import Rollout
from common.verifier import Verifier


def repl_memory(owner: int) -> list[dict]:
    """Private and proportional memory (GiB) of every Lean REPL descended from this process."""
    import psutil
    out = []
    for c in psutil.Process(owner).children(recursive=True):
        try:
            if c.name() != "repl":
                continue
            d = {}
            for line in open(f"/proc/{c.pid}/smaps_rollup"):
                p = line.split()
                if len(p) >= 3 and p[0] in ("Rss:", "Pss:", "Pss_Anon:", "Private_Dirty:"):
                    d[p[0][:-1]] = int(p[1]) / 1048576
            out.append(d)
        except Exception:
            continue
    return out


def watch(owner: int, stop: threading.Event, every: float, log: list):
    while not stop.wait(every):
        m = repl_memory(owner)
        if m:
            log.append({k: float(np.sum([x[k] for x in m])) for k in m[0]} | {"n": len(m),
                       "max_anon": float(max(x["Pss_Anon"] for x in m))})


def pick_jobs(a) -> list[tuple[str, int]]:
    rate = {r["id"]: r["passes"] / r["n"] for r in map(json.loads, open(a.pooled))}
    probs = {r["id"]: r for r in map(json.loads, open(a.train))}
    hard = {i for i, p in rate.items() if a.lo <= p <= a.hi and i in probs}
    rng = np.random.default_rng(a.seed)
    files = sorted(glob.glob(f"{a.run}/rollouts/step_*.jsonl.gz"))
    rng.shuffle(files)
    jobs = []
    for p in files:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["problem_id"] in hard:
                    pr = probs[r["problem_id"]]
                    h, st = split_prompt(pr["prompt"])
                    ro = Rollout(r["problem_id"], st, pr["prompt"], r["completion"], [], [], header=h,
                                 prompt_token_ids=[], truncated=False, sample_logprobs=[])
                    jobs.append(build_code(ro, cut_proof(r["completion"])))
        if len(jobs) >= a.n * 3:
            break
    idx = rng.permutation(len(jobs))[:a.n]
    return [jobs[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = pick_jobs(a)
    v = Verifier(a.workers, recycle_after=200, max_uss_gb=6.0)
    stop, mem = threading.Event(), []
    threading.Thread(target=watch, args=(os.getpid(), stop, 5.0, mem), daemon=True).start()
    t0 = time.time()
    res = v.verify_many([c for c, _ in jobs], a.timeout, all_tactics=True, proof_offsets=[o for _, o in jobs])
    wall = time.time() - t0
    stop.set()
    v.close()
    sec = np.array([60.0 if r.timed_out else r.seconds for r in res])
    with open(a.out, "w") as f:
        for (c, _), r, s in zip(jobs, res, sec):
            f.write(json.dumps({"seconds": float(s), "timed_out": r.timed_out, "passed": r.passed, "crashed": r.crashed,
                                "code": c}) + "\n")
    print(f"n {len(res)} wall {wall:.0f}s passed {np.mean([r.passed for r in res]):.3f} "
          f"crashed {np.mean([r.crashed for r in res]):.3f} timeout@60 {np.mean([r.timed_out for r in res]):.3f}")
    print(f"mean s {sec.mean():.2f} median {np.median(sec):.2f} p90 {np.quantile(sec, .9):.1f}")
    for cap in (5, 7, 10, 15, 30, 45, 60):
        print(f"cap {cap}: mean s {np.minimum(sec, cap).mean():.2f}, over-cap share {(sec >= cap).mean():.3f}")
    if mem:
        anon = [m["Pss_Anon"] / m["n"] for m in mem]
        print(f"mem samples {len(mem)}: anon/REPL mean {np.mean(anon):.2f} p95 {np.quantile(anon, .95):.2f} GiB; "
              f"max single REPL anon {max(m['max_anon'] for m in mem):.2f}; rss/REPL {np.mean([m['Rss'] / m['n'] for m in mem]):.2f}")


if __name__ == "__main__":
    main()
