"""Pools every source, removes statements that repeat an eval problem or the 10k training prompts, and writes
the candidate list with a per-rule leakage report. MiniF2F-valid and ProofNet-valid are compared against test
only. Needs no Lean.

    python -m hard.build_candidates --data_dir src --ds ds --stp stp_assets --train train_10k.jsonl --out candidates.jsonl
    (src holds lean_workbook/lean_workbook.json, lean_workbook/wkbk_1009.parquet and a compfiles clone)
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor

from common.code import split_prompt, theorem_name
from common.data import load_jsonl, signature
from hard import leakage, sources

_index = None


def _init(statements):
    global _index
    _index = leakage.Index(statements)


def _rule(st):
    return _index.rule(st)


def test_statements(ds: str, stp: str) -> list[str]:
    out = [r["formal_statement"] for f in ("minif2f.jsonl", "proofnet.jsonl") for r in load_jsonl(f"{ds}/{f}")
           if r["split"] == "test"]
    out += [r["formal_statement"] for r in json.load(open(f"{stp}/miniF2F_lean.json")) if r.get("split", "test") == "test"]
    out += [r["formal_statement"] for r in load_jsonl(f"{stp}/proofnet.jsonl") if r.get("split", "test") == "test"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--stp", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    wb, wb_stats = sources.workbook(f"{a.data_dir}/lean_workbook/lean_workbook.json",
                                    f"{a.data_dir}/lean_workbook/wkbk_1009.parquet")
    rows = wb + sources.eval_split(f"{a.ds}/minif2f.jsonl", "valid", "minif2f_valid") \
        + sources.eval_split(f"{a.ds}/proofnet.jsonl", "valid", "proofnet_valid") + sources.compfiles(f"{a.data_dir}/compfiles")
    print("workbook", wb_stats)
    print("raw", collections.Counter(r["source"] for r in rows))
    tests = test_statements(a.ds, a.stp)
    names = {theorem_name(s) for s in tests}
    with ProcessPoolExecutor(a.procs, initializer=_init, initargs=(tests,)) as ex:
        rules = list(ex.map(_rule, [r["statement"] for r in rows], chunksize=200))
    report = collections.Counter()
    train_sigs = {signature(split_prompt(r["prompt"])[1]) for r in load_jsonl(a.train)}
    seen, keep, removed = set(), [], []
    for r, rule in zip(rows, rules):
        if rule is None and theorem_name(r["statement"]) in names:
            rule = "name"
        if rule:
            report[(r["source"], rule)] += 1
            removed.append({"id": r["id"], "rule": rule, "statement": r["statement"]})
            continue
        sig = leakage.bag_key(r["statement"])
        if sig in seen:
            report[(r["source"], "self_duplicate")] += 1
            continue
        seen.add(sig)
        if signature(r["statement"]) in train_sigs:
            report[(r["source"], "in_train_10k")] += 1
            continue
        keep.append(r)
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(a.out + ".removed.jsonl", "w") as f:
        for r in removed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("leakage report", sorted((f"{k[0]}/{k[1]}", v) for k, v in report.items()))
    print("kept", collections.Counter(r["source"] for r in keep))
    print("classes kept", collections.Counter(r["class"] for r in keep))
    mf = [sources.stmt_class(sources.to_statement(r["formal_statement"])) for r in load_jsonl(f"{a.ds}/minif2f.jsonl")
          if r["split"] == "test"]
    print("classes MiniF2F-test", collections.Counter(mf))


if __name__ == "__main__":
    main()
