"""Verifies screen samples with Lean in rounds, so cost goes to prompts still in doubt: a prompt stops once its
statement fails to elaborate or it passes often enough to be plainly easy. Appends one row per sample, so it can
be stopped and rerun. Each chunk sizes its pool to what a machine-wide REPL cap (--cap) leaves free. A pass is
itself proof that the statement elaborates and is true, so no separate elaboration pass is run.

    python -m hard.screen_verify --samples a.jsonl.gz b.jsonl.gz --screen screen.jsonl --out verdicts.jsonl
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import time

from common.code import build_code, cut_proof, split_prompt
from common.data import load_jsonl
from common.types import Rollout
from hard.bench_lean import repl_memory


def other_repls() -> int:
    """Lean REPLs running on this host outside this process tree."""
    import psutil
    mine = {c.pid for c in psutil.Process().children(recursive=True)}
    return sum(p.info["name"] == "repl" and p.pid not in mine for p in psutil.process_iter(["name"]))


def statement_error(res, code_prefix: str) -> bool:
    """True if Lean reports an error located before the `by` that opens the proof."""
    lines = code_prefix.split("\n")
    by_line, by_col = len(lines), len(lines[-1]) - 2
    for m in res.messages:
        if m["severity"] == "error" and (m["line"], m["col"]) < (by_line, by_col):
            return True
    return False


def make_job(row: dict, completion: str) -> tuple[str, int]:
    h, st = split_prompt(row["prompt"])
    ro = Rollout(row["id"], st, row["prompt"], completion, header=h)
    return build_code(ro, cut_proof(completion))


def next_jobs(state: dict, samples: dict, round_size: int, limit: int) -> list[tuple[str, int]]:
    """Up to `limit` (id, sample index) pairs, least-verified prompts first."""
    active = [(s["n"], i) for i, s in state.items() if not s["stop"] and s["n"] < len(samples[i])]
    active.sort()
    out = []
    for _, i in active:
        s = state[i]
        for k in range(s["n"], min(s["n"] + round_size, len(samples[i]))):
            out.append((i, k))
        if len(out) >= limit:
            break
    return out


def update(state: dict, i: str, passed: bool, stmt_err: bool, easy_passes: int):
    s = state[i]
    s["n"] += 1
    s["c"] += int(passed)
    if stmt_err:
        s["stop"] = "statement"
    elif s["c"] >= easy_passes and s["c"] / s["n"] >= 0.6:
        s["stop"] = "easy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--screen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--easy_passes", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=120)
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--hours", type=float, default=12.0)
    a = ap.parse_args()
    from common.verifier import Verifier
    rows = {r["id"]: r for f in a.screen for r in load_jsonl(f)}
    samples = {}
    for p in a.samples:
        with gzip.open(p, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                samples[r["id"]] = r["samples"]
    state = {i: {"n": 0, "c": 0, "stop": ""} for i in samples}
    if os.path.exists(a.out):
        for v in load_jsonl(a.out):
            if v["id"] in state:
                update(state, v["id"], v["passed"], v["stmt_err"], a.easy_passes)
    pool, size, t0, done = None, 0, time.time(), 0
    while time.time() - t0 < a.hours * 3600:
        jobs = next_jobs(state, samples, a.round, a.chunk)
        if not jobs:
            break
        want = min(a.cap, a.cap - other_repls())
        if want < 1:
            if pool is not None:
                pool.close()
                pool, size = None, 0
            time.sleep(60)
            continue
        if pool is None or want != size:
            if pool is not None:
                pool.close()
            pool, size = Verifier(want), want
            print(f"[screen] pool {size} workers", flush=True)
        built = [make_job(rows[i], samples[i][k]) for i, k in jobs]
        res = pool.verify_many([c for c, _ in built], a.timeout, False, [o for _, o in built])
        with open(a.out, "a") as f:
            for (i, k), (c, o), r in zip(jobs, built, res):
                err = statement_error(r, c[:o])
                update(state, i, r.passed, err, a.easy_passes)
                f.write(json.dumps({"id": i, "k": k, "passed": r.passed, "timed_out": r.timed_out, "crashed": r.crashed,
                                    "stmt_err": err, "seconds": round(r.seconds, 2)}) + "\n")
        done += len(jobs)
        stops = collections.Counter(s["stop"] for s in state.values())
        mem = repl_memory(os.getpid())
        anon = sum(m["Pss_Anon"] for m in mem) / max(1, len(mem))
        print(f"[screen] {done} verified {done / (time.time() - t0):.2f}/s, stops {dict(stops)}, "
              f"anon/REPL {anon:.2f} GiB max {max((m['Pss_Anon'] for m in mem), default=0):.2f}, "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)
    if pool is not None:
        pool.close()
    print("SCREEN_DONE", flush=True)


if __name__ == "__main__":
    main()
