"""Gets Lean's messages for every parent proof: reused from the failure audit's re-run when it has the
same code, otherwise re-verified at 60 s. Parents that pass or time out on re-run are dropped later.

    ARL_LEAN_WORKERS=10 python -m plan.repair.errors --parents parents.jsonl --audit results.jsonl --out errors.jsonl
"""
from __future__ import annotations

import argparse
import os

from plan.repair.io import read, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", required=True)
    ap.add_argument("--audit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args()
    parents = read(a.parents)
    known = {}
    if a.audit and os.path.exists(a.audit):
        known = {r["code"]: r["msgs"] for r in read(a.audit) if r.get("status") == "ok"}
    todo = sorted({p["code"]: p["proof_offset"] for p in parents if p["code"] not in known}.items())
    print(f"{len(parents)} parents, {len(parents) - len(todo)} reused, {len(todo)} to verify", flush=True)
    res = {}
    if todo:
        from common.verifier import make_verifier
        v = make_verifier()
        out = v.verify_many([c for c, _ in todo], a.timeout, proof_offsets=[o for _, o in todo])
        v.close()
        res = {c: r for (c, _), r in zip(todo, out)}
    rows = []
    for c in dict.fromkeys(p["code"] for p in parents):
        if c in known:
            rows.append({"code": c, "msgs": known[c], "passed": False, "timed_out": False, "source": "audit"})
        else:
            r = res[c]
            rows.append({"code": c, "msgs": r.messages, "passed": r.passed, "timed_out": r.timed_out or r.crashed,
                         "source": "reverify"})
    write(a.out, rows)


if __name__ == "__main__":
    main()
