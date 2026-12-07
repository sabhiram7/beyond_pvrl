"""Verifies eval samples written by common.eval_generate and prints the score (lax and strict):
the share of each problem's samples that pass, averaged over problems, x100.
Identical codes are verified once. Resumable: results already in --out are skipped.

    python -m common.eval_verify --samples a.jsonl.gz [b.jsonl.gz ...] --out results.jsonl.gz --problems 244
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os

from common.score import mean_score, problem_keys


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def summarise(rows: list[dict], n_problems: int) -> dict:
    keys = problem_keys(rows)
    problems = sorted(set(keys))
    if len(problems) < n_problems:
        problems += [f"__missing_{i}" for i in range(n_problems - len(problems))]
    out = {"problems": n_problems, "samples": len(rows)}
    for key, name in (("pass_lax", "score_lax"), ("passed", "score_strict")):
        counts = collections.defaultdict(lambda: [0, 0])
        for kk, r in zip(keys, rows):
            counts[kk][0] += 1
            counts[kk][1] += int(r[key])
        out[name] = round(100 * mean_score({p: tuple(v) for p, v in counts.items()}, problems), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--problems", type=int, required=True)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--verify_only", action="store_true", help="fill the cache, skip summaries")
    ap.add_argument("--retry_timeouts", action="store_true", help="re-verify cached timeouts and crashes")
    a = ap.parse_args()
    from common.verifier import make_verifier
    samples = [x for p in a.samples for x in read(p)]
    done = {}
    if os.path.exists(a.out):
        for r in read(a.out):
            done[r["code"]] = r
        if a.retry_timeouts:
            done = {c: r for c, r in done.items() if not (r["timed_out"] or r["crashed"])}
    from common.code import split_header
    todo = sorted(dict.fromkeys(x["code"] for x in samples if x["code"] not in done), key=lambda c: split_header(c)[0])
    print(f"{len(samples)} samples, {len({x['code'] for x in samples})} distinct, {len(todo)} to verify", flush=True)
    if todo:
        verifier = make_verifier()
        offs = {x["code"]: x["proof_offset"] for x in samples}
        chunks, cur = [], []
        for c in todo:
            if cur and (len(cur) >= a.chunk or split_header(c)[0] != split_header(cur[-1])[0]):
                chunks.append(cur)
                cur = []
            cur.append(c)
        if cur:
            chunks.append(cur)
        done_n = 0
        for chunk in chunks:
            res = verifier.verify_many(chunk, a.timeout, proof_offsets=[offs[c] for c in chunk])
            opener = gzip.open if a.out.endswith(".gz") else open
            with opener(a.out, "at") as f:
                for c, v in zip(chunk, res):
                    done[c] = {"code": c, "passed": v.passed, "pass_lax": v.pass_lax, "timed_out": v.timed_out,
                               "crashed": v.crashed, "seconds": v.seconds, "reason": v.reason, "banned": v.banned}
                    f.write(json.dumps(done[c], ensure_ascii=False) + "\n")
            done_n += len(chunk)
            print(f"verified {done_n}/{len(todo)}", flush=True)
        verifier.close()
    if a.verify_only:
        return
    keys = ("passed", "pass_lax", "timed_out")
    by_file = {p: [{**x, **{k: done[x["code"]][k] for k in keys}} for x in read(p)] for p in a.samples}
    rows = [r for rs in by_file.values() for r in rs]
    for p, rs in by_file.items():
        print(os.path.basename(p), json.dumps(summarise(rs, a.problems)))
    if len(a.samples) > 1:
        print("pooled", "+".join(os.path.basename(p) for p in a.samples), json.dumps(summarise(rows, a.problems)))


if __name__ == "__main__":
    main()
