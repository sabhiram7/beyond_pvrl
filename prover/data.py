"""Loads miniF2F and ProofNet statements (valid/test) from the STP assets copied to /data/datasets."""
import json

ROOT = "/data/datasets/stp_assets"


def minif2f(split):
    rows = json.load(open(f"{ROOT}/miniF2F_lean.json"))
    return [r["formal_statement"] for r in rows if r["split"] == f"miniF2F {split}"]


def proofnet(split):
    rows = [json.loads(line) for line in open(f"{ROOT}/proofnet.jsonl")]
    return [r["formal_statement"] for r in rows if r["split"] == f"Proofnet {split}"]
