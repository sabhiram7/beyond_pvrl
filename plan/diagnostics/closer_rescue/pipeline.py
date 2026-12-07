"""Runs the closer-rescue measurement on vivi. Stages write jsonl files into --out and are skipped
when their file already exists:
  verified.jsonl  every sample verified (60 s) with tactic spans
  rescue.jsonl    per failed proof: its failing spots, variant A (all spots -> portfolio),
                  variant B (one spot -> portfolio, the others -> sorry)
  solo.jsonl      for A-rescued proofs and B-closed spots: each closer alone

    python -m plan.diagnostics.closer_rescue.pipeline --samples train500.jsonl.gz --out DIR [--limit N]"""
from __future__ import annotations

import argparse
import os
import time

from common.verifier import make_verifier
from plan.diagnostics.closer_rescue.closers import CLOSERS, portfolio, single
from plan.diagnostics.closer_rescue.load import read_jsonl, result_dict, write_jsonl
from plan.diagnostics.closer_rescue.rewrite import all_with, only_with
from plan.diagnostics.closer_rescue.spots import failing_spots

TIMEOUT = 60.0


def verify(verifier, rows: list[dict], codes: list[str], offsets: list[int], tactics: bool = False) -> list[dict]:
    res = verifier.verify_many(codes, TIMEOUT, all_tactics=tactics, proof_offsets=offsets)
    return [result_dict(r) for r in res]


def stage_verified(verifier, samples: list[dict], path: str) -> list[dict]:
    if os.path.exists(path):
        return read_jsonl(path)
    t0 = time.time()
    res = verify(verifier, samples, [s["code"] for s in samples], [s["proof_offset"] for s in samples], True)
    rows = [{"idx": i, "problem_id": s["problem_id"], "code": s["code"], "proof_offset": s["proof_offset"],
             "truncated": s.get("truncated"), "res": r} for i, (s, r) in enumerate(zip(samples, res))]
    write_jsonl(path, rows)
    print(f"verified {len(rows)} in {time.time() - t0:.0f}s", flush=True)
    return rows


def short(r: dict) -> dict:
    errs = [m["text"][:200] for m in r["messages"] if m["severity"] == "error"]
    return {"passed": r["passed"], "reason": r["reason"], "timed_out": r["timed_out"], "seconds": r["seconds"],
            "n_errors": len(errs), "first_error": errs[0] if errs else ""}


def stage_rescue(verifier, vrows: list[dict], path: str) -> list[dict]:
    if os.path.exists(path):
        return read_jsonl(path)
    failed = [v for v in vrows if not v["res"]["passed"]]
    plans = []
    for v in failed:
        r = v["res"]
        spots, lost = failing_spots(v["code"], v["proof_offset"], r["messages"], r["tactics"])
        plans.append((v, spots, lost))
    jobs = []
    for pi, (v, spots, _) in enumerate(plans):
        if not spots:
            continue
        jobs.append((pi, "A", -1, all_with(v["code"], spots, portfolio())))
        jobs.extend((pi, "B", i, only_with(v["code"], spots, i, portfolio())) for i in range(len(spots)))
    t0 = time.time()
    res = verify(verifier, None, [j[3] for j in jobs], [plans[j[0]][0]["proof_offset"] for j in jobs])
    print(f"rescue compiles {len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    out = [{"idx": v["idx"], "problem_id": v["problem_id"], "orig_seconds": v["res"]["seconds"],
            "orig_timed_out": v["res"]["timed_out"], "lost_errors": lost,
            "spots": [{"start": s.start, "end": s.end, "kind": s.kind, "error": s.error[:200]} for s in spots],
            "A": None, "B": []} for v, spots, lost in plans]
    for (pi, kind, i, _), r in zip(jobs, res):
        if kind == "A":
            out[pi]["A"] = short(r)
        else:
            out[pi]["B"].append(short(r) | {"closed": r["messages"] is not None and short(r)["n_errors"] == 0
                                            and not r["timed_out"] and not r["crashed"]})
    write_jsonl(path, out)
    return out


def stage_solo(verifier, vrows: list[dict], rescue: list[dict], path: str) -> list[dict]:
    if os.path.exists(path):
        return read_jsonl(path)
    by_idx = {v["idx"]: v for v in vrows}
    jobs = []
    for r in rescue:
        v = by_idx[r["idx"]]
        spots = failing_spots(v["code"], v["proof_offset"], v["res"]["messages"], v["res"]["tactics"])[0]
        if r["A"] and r["A"]["passed"]:
            jobs.extend((r["idx"], "A", -1, c, all_with(v["code"], spots, single(c))) for c in CLOSERS)
        for i, b in enumerate(r["B"]):
            if b["closed"]:
                jobs.extend((r["idx"], "B", i, c, only_with(v["code"], spots, i, single(c))) for c in CLOSERS)
    t0 = time.time()
    res = verify(verifier, None, [j[4] for j in jobs], [by_idx[j[0]]["proof_offset"] for j in jobs])
    print(f"solo compiles {len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    out = []
    for (idx, kind, i, c, _), r in zip(jobs, res):
        ok = r["passed"] if kind == "A" else short(r)["n_errors"] == 0 and not r["timed_out"] and not r["crashed"]
        out.append({"idx": idx, "variant": kind, "spot": i, "closer": c, "ok": ok, "seconds": r["seconds"]})
    write_jsonl(path, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    samples = read_jsonl(a.samples)
    if a.limit:
        samples = samples[: a.limit]
    verifier = make_verifier()
    vrows = stage_verified(verifier, samples, f"{a.out}/verified.jsonl")
    rescue = stage_rescue(verifier, vrows, f"{a.out}/rescue.jsonl")
    stage_solo(verifier, vrows, rescue, f"{a.out}/solo.jsonl")
    verifier.close()


if __name__ == "__main__":
    main()
