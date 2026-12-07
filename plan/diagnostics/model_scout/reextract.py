"""Rebuilds the code column of gen_dsp2 samples from their stored completions, after a fix to the proof
extraction, so nothing has to be regenerated.

    python -m plan.diagnostics.model_scout.reextract --data proofnet.jsonl --samples in.jsonl.gz --out out.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json

from common.code import theorem_name
from common.data import load_jsonl
from common.eval_verify import read
from common.dsp2_format import extract_proof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = [r for r in load_jsonl(a.data) if r["split"] == a.split]
    by_offset = {}
    for r in probs:
        by_offset.setdefault(r["name"], []).append(r)
    with gzip.open(a.out, "wt") as f:
        for s in read(a.samples):
            prefix = s["code"][: s["proof_offset"]]
            r = next(p for p in by_offset[s["problem_id"]] if p["header"] + p["formal_statement"] == prefix)
            stmt = r["formal_statement"]
            s["code"] = prefix + extract_proof(s["completion"], theorem_name(stmt), stmt)
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
