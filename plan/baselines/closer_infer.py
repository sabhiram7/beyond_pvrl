"""Closer-portfolio rows: a model's eval samples where every failed proof gets its failing spots replaced
by the closer portfolio (plan/diagnostics/closer_rescue, variant A: all spots, `first | linarith |
nlinarith | ...`). No extra generation calls, only Lean. A sample counts as passed if the original or
the rewritten proof passes; pass@k uses the same unbiased estimator as every other row.
Problems whose pass@k is already 1 (fewer than k failures) are skipped, as are timed-out originals.

Writes <eval>/<name>_<ds>.jsonl.gz (the source's records, rescued ones carrying the rewritten code),
verdicts in <eval>/verify_<name>.jsonl, and <eval>/<name>_summary.json.

    python -m plan.baselines.closer_infer --eval_dir /data/outputs/eval --source base --name base_closer \\
        [--k 32] [--datasets minif2f proofnet] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os

from plan.baselines.io import DATASETS, by_problem, read, verdicts, verify_into, write
from plan.diagnostics.closer_rescue.closers import portfolio
from plan.diagnostics.closer_rescue.rewrite import all_with
from plan.diagnostics.closer_rescue.spots import failing_spots

TIMEOUT = 60.0


def run_dataset(a, ds: str, ver: dict, verifier, work: str) -> dict:
    samples = by_problem(read(f"{a.eval_dir}/{a.source}_{ds}.jsonl.gz"))
    pids = sorted(samples)[: a.limit] if a.limit else sorted(samples)
    ok = lambda s: bool(ver.get(s["code"], {}).get("passed"))
    todo = []
    for p in pids:
        fails = [s for s in samples[p] if not ok(s)]
        if len(fails) >= a.k:
            todo += [s for s in fails if not ver.get(s["code"], {}).get("timed_out")]
    print(f"{ds}: {len(pids)} problems, {len(todo)} failures to rewrite", flush=True)
    full = verify_into(verifier, f"{work}/tactics_{ds}.jsonl.gz", [(s["code"], s["proof_offset"]) for s in todo],
                       TIMEOUT, keep_messages=True, all_tactics=True)
    rewrites = {}
    for s in todo:
        r = full[s["code"]]
        if r["passed"] or r["timed_out"] or r.get("crashed"):
            continue
        spots, _ = failing_spots(s["code"], s["proof_offset"], r["messages"], r["tactics"] or [])
        if spots:
            rewrites[s["code"]] = all_with(s["code"], spots, portfolio())
    offs = {s["code"]: s["proof_offset"] for s in todo}
    rver = verify_into(verifier, f"{a.eval_dir}/verify_{a.name}.jsonl",
                       [(c, offs[o]) for o, c in rewrites.items()], TIMEOUT, keep_messages=False)
    rows, rescued = [], 0
    for p in pids:
        for s in samples[p]:
            new = rewrites.get(s["code"])
            hit = new is not None and not ok(s) and bool(rver.get(new, {}).get("passed"))
            rescued += hit
            rows.append({"problem_id": p, "k": s["k"], "code": new if hit else s["code"],
                         "proof_offset": s["proof_offset"]})
    write(f"{a.eval_dir}/{a.name}_{ds}.jsonl.gz", rows)
    return {"problems": len(pids), "failures_rewritten": len(rewrites), "rescued": rescued,
            "rescue_rate": round(rescued / max(1, len(rewrites)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default=os.environ.get("EVAL_DIR", "/data/outputs/eval"))
    ap.add_argument("--source", default="base")
    ap.add_argument("--name", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from common.verifier import make_verifier
    work = f"{a.eval_dir}/work_{a.name}"
    os.makedirs(work, exist_ok=True)
    ver = verdicts(a.eval_dir)
    verifier = make_verifier()
    summary = {ds: run_dataset(a, ds, ver, verifier, work) for ds in a.datasets}
    verifier.close()
    json.dump(summary, open(f"{a.eval_dir}/{a.name}_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    open(f"{a.eval_dir}/{a.name}.EVAL_DONE", "w").close()


if __name__ == "__main__":
    main()
