"""Gate diagnostic for C1. Reads base-model samples with their full-proof verification, runs the
plan checks on every failed sample, and writes per-sample rows, the refuted claims (for a manual
false-positive audit) and a summary with the gate verdict.

    python -m plan.gate --samples samples.jsonl --out outputs/gate_stp \\
        --verifier common.verifier:make_verifier [--no-lean] [--batch 64]

Each sample line: {"problem_id", "theorem", "completion", "verify": {...VerifyResult fields}}, or
{"problem_id", "completion", "code", "proof_offset"} without a verify result, in which case the full
proof is verified first (--verify-timeout) and the verified rows are saved to <out>/verified.jsonl.
Gzipped input is fine. --no-lean skips all extra calls (structure-only statistics)."""
from __future__ import annotations

import argparse
import gzip
import importlib
import json
import os
import time

from plan.config import PlanCreditConfig
from plan.credit import RolloutReport, assess_group
from plan.analysis import analyse
from plan.gate_stats import sample_row, summarize
from plan.ptypes import Rollout, VerifyResult
from plan.phi import unit_phis


def _split(code: str, offset: int) -> tuple[str, str]:
    from common.code import split_header
    return split_header(code[:offset])


def load_samples(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_rollout(d: dict) -> Rollout:
    v = d.get("verify")
    vr = None if v is None else VerifyResult(bool(v.get("passed")), v.get("messages") or [], v.get("axioms") or [],
                                             bool(v.get("timed_out")), float(v.get("seconds") or 0.0))
    r = Rollout(str(d["problem_id"]), d.get("theorem", ""), d.get("prompt", ""), d["completion"], verify=vr)
    if d.get("code"):
        header, theorem = _split(d["code"], d["proof_offset"])
        r.theorem = d.get("theorem") or theorem
        for k, val in (("header", header), ("code", d["code"]), ("proof_offset", d["proof_offset"])):
            setattr(r, k, val)
    return r


def verify_missing(rows: list[dict], verifier, timeout: float) -> list[dict]:
    todo = [d for d in rows if d.get("verify") is None]
    if not todo:
        return rows
    t0 = time.time()
    res = verifier.verify_many([d["code"] for d in todo], timeout)
    for d, vr in zip(todo, res):
        d["verify"] = {k: getattr(vr, k) for k in ("passed", "messages", "axioms", "timed_out", "seconds")}
    print(f"verified {len(todo)} full proofs in {time.time() - t0:.0f}s")
    return rows


def make_verifier(spec: str):
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)()


def reports_without_lean(batch, cfg) -> list[RolloutReport]:
    out = []
    for r in batch:
        an = analyse(r, cfg)
        out.append(RolloutReport(an, None, unit_phis(an, None, cfg)))
    return out


def run(samples: list[Rollout], verifier, cfg: PlanCreditConfig, batch: int) -> list[dict]:
    rows = []
    t0 = time.time()
    for k in range(0, len(samples), batch):
        chunk = samples[k:k + batch]
        reps = assess_group(chunk, verifier, cfg) if verifier else reports_without_lean(chunk, cfg)
        rows.extend(sample_row(r.problem_id, r.theorem, rep) for r, rep in zip(chunk, reps))
        print(f"{k + len(chunk)}/{len(samples)} samples, {time.time() - t0:.0f}s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verifier", default=os.environ.get("PLAN_VERIFIER"))
    ap.add_argument("--no-lean", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--header-file", default=None)
    ap.add_argument("--verify-timeout", type=float, default=60.0)
    args = ap.parse_args()
    cfg = PlanCreditConfig()
    if args.header_file:
        with open(args.header_file) as f:
            cfg = PlanCreditConfig(header=f.read())
    verifier = None if args.no_lean else make_verifier(args.verifier)
    os.makedirs(args.out, exist_ok=True)
    data = load_samples(args.samples)
    if verifier is not None and any(d.get("verify") is None for d in data):
        data = verify_missing(data, verifier, args.verify_timeout)
        with open(os.path.join(args.out, "verified.jsonl"), "w") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in data)
    rows = run([to_rollout(d) for d in data], verifier, cfg, args.batch)
    with open(os.path.join(args.out, "rows.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(os.path.join(args.out, "refuted.jsonl"), "w") as f:
        for r in rows:
            for s in r.get("refuted_statements", []):
                rec = {"problem_id": r["problem_id"], "theorem": r.get("theorem"), "proof": r.get("proof"), **s}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
