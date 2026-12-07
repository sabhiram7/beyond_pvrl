"""Builds train_hard_dsp.jsonl from the DeepSeek-Prover-V2 screen: per-prompt pass rate from common.eval_verify verdicts
(strict), keeps prompts with lo < rate <= hi, drops MiniF2F/ProofNet-test look-alikes (hard.leakage at the build_set
threshold, plus same theorem name), contradictory hypotheses (hard.build_set's False check) and repeated statements.
Also reports yield per pool bucket and the length of passing samples, which sets the training max_tokens.

    python -m hard.build_dsp_set --pool pool.jsonl --samples s0.jsonl.gz ... --verify v0.jsonl.gz ... \
        --ds ds --stp stp_assets --out train_hard_dsp.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from common.code import theorem_name, split_prompt
from common.data import load_jsonl
from common.eval_verify import read
from hard import leakage
from hard.build_candidates import test_statements
from hard.build_set import FALSE_CLOSERS, dedupe, false_goal

KEYS = ("id", "prompt", "header", "source", "class", "tier", "n", "c", "rate", "bucket")


def tally(samples: list[dict], verdicts: dict) -> dict:
    out = collections.defaultdict(lambda: {"n": 0, "c": 0, "to": 0, "proof": None})
    for s in samples:
        t, v = out[s["problem_id"]], verdicts[s["code"]]
        t["n"] += 1
        t["c"] += int(v["passed"])
        t["to"] += int(v["timed_out"])
        if v["passed"] and t["proof"] is None:
            t["proof"] = s["code"][s["proof_offset"]:]
    return out


def contradictory(rows: list[dict], st: dict, verifier, timeout: float) -> set[str]:
    jobs = []
    for r in rows:
        goal = false_goal(split_prompt(r["prompt"])[1])
        if goal:
            jobs.append((r["id"], r["header"] + goal + "\n  " + FALSE_CLOSERS))
            jobs.append((r["id"], r["header"] + goal + st[r["id"]]["proof"]))
    res = verifier.verify_many([c for _, c in jobs], timeout)
    return {i for (i, _), x in zip(jobs, res) if x.passed}


def length_report(samples: list[dict], verdicts: dict) -> dict:
    n = np.array([s["n_tokens"] for s in samples])
    p = np.array([s["n_tokens"] for s in samples if verdicts[s["code"]]["passed"]])
    out = {"samples": len(n), "truncated": int(sum(s["truncated"] for s in samples)), "passed": len(p),
           "all_q50_90_99": np.percentile(n, [50, 90, 99]).tolist(),
           "passed_q50_90_99_max": np.percentile(p, [50, 90, 99]).tolist() + [int(p.max())] if len(p) else []}
    for cap in (1024, 1536, 2048, 3072):
        out[f"over_{cap}"] = {"all": round(float((n > cap).mean()), 4), "passed": int((p > cap).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--verify", nargs="+", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--stp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=0.6)
    ap.add_argument("--min_n", type=int, default=8)
    ap.add_argument("--jaccard", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool = {r["id"]: r for r in load_jsonl(a.pool)}
    samples = [s for p in a.samples for s in read(p)]
    verdicts = {v["code"]: v for p in a.verify for v in read(p)}
    samples = [s for s in samples if s["code"] in verdicts]
    st = tally(samples, verdicts)
    rate = {i: t["c"] / t["n"] for i, t in st.items() if t["n"] >= a.min_n}
    report = {"screened": len(rate), "lengths": length_report(samples, verdicts),
              "timeout_rate": round(sum(t["to"] for t in st.values()) / max(1, len(samples)), 4)}
    tier = lambda x: "zero" if x == 0 else "band" if a.lo < x <= a.hi else "easy"
    report["by_bucket"] = {b: dict(collections.Counter(tier(x) for i, x in rate.items() if pool[i]["bucket"] == b))
                           for b in sorted({r["bucket"] for r in pool.values()})}
    band = [pool[i] for i, x in rate.items() if tier(x) == "band"]
    tests = test_statements(a.ds, a.stp)
    index, names = leakage.Index(tests, jaccard=a.jaccard), {theorem_name(s) for s in tests}
    leak = collections.Counter()
    clean = []
    for r in band:
        stmt = split_prompt(r["prompt"])[1]
        rule = "same_name" if theorem_name(stmt) in names else index.rule(stmt)
        if rule:
            leak[rule] += 1
        else:
            clean.append(r)
    report["leakage_removed"] = dict(leak)
    from common.verifier import make_verifier
    v = make_verifier()
    bad = contradictory(clean, st, v, 15.0)
    v.close()
    report["contradictory"] = len(bad)
    rows = dedupe([r for r in clean if r["id"] not in bad])
    report["duplicates"] = len(clean) - len(bad) - len(rows)
    for r in rows:
        t = st[r["id"]]
        r.update(tier="band", n=t["n"], c=t["c"], rate=t["c"] / t["n"])
    rows = [rows[i] for i in np.random.default_rng(a.seed).permutation(len(rows))]
    with open(a.out, "w") as f:
        f.writelines(json.dumps({k: r.get(k) for k in KEYS}, ensure_ascii=False) + "\n" for r in rows)
    report["train"] = {"n": len(rows), "bucket": dict(collections.Counter(r["bucket"] for r in rows)),
                       "c_of_8": dict(sorted(collections.Counter(r["c"] for r in rows).items())),
                       "class": dict(collections.Counter(r["class"] for r in rows)),
                       "rate_mean": round(float(np.mean([r["rate"] for r in rows])), 3) if rows else None}
    json.dump(report, open(a.out.replace(".jsonl", ".report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
