"""Counts how passing base proofs open, on data that is not MiniF2F-test: the MiniF2F-valid gate samples
and the hard-run screen samples (Lean Workbook, compfiles). Used to pick the forced openers.

    python -m plan.diagnostics.opener_test.first_tactics --gate_dir <arl_hard/gate> --screen_dir <arl_hard/data>
"""
from __future__ import annotations

import argparse
import collections
import re

from plan.repair.io import read

HEAD = re.compile(r"^[A-Za-z_][\w!?'.]*")


def first_line(proof: str) -> str:
    for line in proof.splitlines():
        s = line.strip()
        if s and not s.startswith("--"):
            return s
    return ""


def family(line: str) -> str:
    m = HEAD.match(line)
    head = m.group(0) if m else line[:12]
    if head in ("nlinarith", "positivity", "linarith") and "sq_nonneg" in line:
        return head + "[sq_nonneg]"
    if head == "have":
        return "have"
    return head


def gate_proofs(gate_dir: str):
    ver = {r["code"]: r["passed"] for r in read(f"{gate_dir}/verify_base_valid.jsonl")}
    for r in read(f"{gate_dir}/base_valid.jsonl.gz"):
        if ver.get(r["code"]):
            yield r["problem_id"], r["code"][r["proof_offset"]:]


def screen_proofs(screen_dir: str):
    ok = {(v["id"], v["k"]) for v in read(f"{screen_dir}/verdicts.jsonl") if v["passed"]}
    for name in ("samples_wb.jsonl.gz", "samples_pri.jsonl.gz"):
        for r in read(f"{screen_dir}/{name}"):
            for k, s in enumerate(r["samples"]):
                if (r["id"], k) in ok:
                    yield r["id"], s


def table(proofs, top: int):
    by_sample = collections.Counter()
    by_problem = collections.defaultdict(set)
    for pid, proof in proofs:
        f = family(first_line(proof))
        by_sample[f] += 1
        by_problem[f].add(pid)
    n = sum(by_sample.values())
    n_prob = len(set().union(*by_problem.values())) if by_problem else 0
    print(f"{n} passing samples on {n_prob} problems")
    for f, c in by_sample.most_common(top):
        print(f"  {f:28s} {c:6d} ({100 * c / n:4.1f}%)  problems {len(by_problem[f])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate_dir", required=True)
    ap.add_argument("--screen_dir", required=True)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    print("MiniF2F-valid gate (base, 64 samples):")
    table(gate_proofs(a.gate_dir), a.top)
    print("hard-run screen (Lean Workbook + compfiles):")
    table(screen_proofs(a.screen_dir), a.top)


if __name__ == "__main__":
    main()
