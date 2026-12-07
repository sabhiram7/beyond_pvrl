"""Data-level Lean checks of ladder (a0), each printing one JSON line.

    statements --ds_dir D      every MiniF2F/ProofNet test statement elaborates with `sorry` under its header
    overhead --samples S.gz    verify time and 15 s timeout rate with vs without allTactics on 1k samples
    envcheck --samples S.gz    header env reuse vs whole-file elaboration agree on the error set (n samples)
    calib --results R.gz --samples S.gz --out C.jsonl   build the timeout-calibration set (1-20 s proofs)
    calibrate --calib C.jsonl  15 s timeout rate of the calibration set on this box, under current load
"""
from __future__ import annotations

import argparse
import gzip
import json
import random

import numpy as np

from common.data import load_jsonl


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]


def statements(a, ver):
    out = {}
    for fname, split in (("minif2f.jsonl", "test"), ("proofnet.jsonl", "test")):
        rows = [r for r in load_jsonl(f"{a.ds_dir}/{fname}") if r["split"] == split]
        codes = [r["header"] + r["formal_statement"].rstrip() + " sorry" for r in rows]
        res = ver.verify_many(codes, 120.0)
        bad = [r["name"] for r, v in zip(rows, res) if v.timed_out or v.crashed
               or any(m["severity"] == "error" for m in v.messages)]
        out[fname] = {"n": len(rows), "headers": len({r["header"] for r in rows}), "failing": bad}
    print(json.dumps(out))


def overhead(a, ver):
    s = random.Random(0).sample(read_gz(a.samples), a.n)
    codes, offs = [x["code"] for x in s], [x["proof_offset"] for x in s]
    plain = ver.verify_many(codes, 15.0, all_tactics=False, proof_offsets=offs)
    tac = ver.verify_many(codes, 15.0, all_tactics=True, proof_offsets=offs)
    t0 = np.array([v.seconds for v in plain])
    t1 = np.array([v.seconds for v in tac])
    print(json.dumps({"n": a.n, "median_plain": float(np.median(t0)), "median_tactics": float(np.median(t1)),
                      "mean_plain": float(t0.mean()), "mean_tactics": float(t1.mean()),
                      "timeout_plain": float(np.mean([v.timed_out for v in plain])),
                      "timeout_tactics": float(np.mean([v.timed_out for v in tac])),
                      "pass_disagree": int(sum(x.passed != y.passed for x, y in zip(plain, tac)))}))


def envcheck(a, ver):
    from common.lean_session import Session
    s = random.Random(1).sample(read_gz(a.samples), a.n)
    res = ver.verify_many([x["code"] for x in s], 60.0)
    sess, disagree, checked = Session(), [], 0
    for x, v in zip(s, res):
        if v.timed_out or v.crashed:
            continue
        try:
            full = sess.run_raw(x["code"], None, 120.0, False)
        except Exception:
            sess.kill()
            continue
        checked += 1
        e_full = sorted((m.start_pos.line, m.start_pos.column) for m in full.messages if m.severity == "error")
        e_env = sorted((m["line"], m["col"]) for m in v.messages if m["severity"] == "error")
        if e_full != e_env:
            disagree.append({"problem": x["problem_id"], "env": e_env, "full": e_full})
    print(json.dumps({"checked": checked, "disagree": len(disagree), "examples": disagree[:5]}))


def calib(a, _ver):
    res = {r["code"]: r for r in read_gz(a.results)}
    pool = [x for x in read_gz(a.samples) if x["code"] in res and (1.0 <= res[x["code"]]["seconds"] <= 20.0
                                                                  or res[x["code"]]["timed_out"])]
    pick = random.Random(2).sample(pool, min(500, len(pool)))
    with open(a.out, "w") as f:
        for x in pick:
            f.write(json.dumps({"code": x["code"], "proof_offset": x["proof_offset"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"calibration_set": len(pick)}))


def calibrate(a, ver):
    rows = load_jsonl(a.calib)
    res = ver.verify_many([r["code"] for r in rows], 15.0, all_tactics=True, proof_offsets=[r["proof_offset"] for r in rows])
    print(json.dumps({"n": len(rows), "timeout_rate_15s": float(np.mean([v.timed_out for v in res])),
                      "mean_seconds": float(np.mean([v.seconds for v in res]))}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["statements", "overhead", "envcheck", "calib", "calibrate"])
    ap.add_argument("--ds_dir", default="/data/datasets/ds")
    ap.add_argument("--samples")
    ap.add_argument("--results")
    ap.add_argument("--calib")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    ver = None
    if a.cmd != "calib":
        from common.verifier import make_verifier
        ver = make_verifier()
    globals()[a.cmd](a, ver)
    if ver:
        ver.close()


if __name__ == "__main__":
    main()
