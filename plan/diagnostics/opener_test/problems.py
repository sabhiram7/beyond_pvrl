"""Picks the MiniF2F problems the base solves at most --max_c times in its 64 strict-verified samples,
keyed by id plus statement as common.passk does, and writes them with their DS rows and base counts.
Defaults read the 8x test eval; --samples/--verify/--split point it at another set (the valid gate).

    python -m plan.diagnostics.opener_test.problems --eval_dir <8x eval> --data minif2f.jsonl --out problems.jsonl
    python -m plan.diagnostics.opener_test.problems --samples base_valid.jsonl.gz --verify verify_base_valid.jsonl \
        --split valid --max_c 48 --data minif2f.jsonl --out problems_valid.jsonl
"""
from __future__ import annotations

import argparse
import collections

from common.passk import problem_keys
from plan.repair.io import read, write


def base_counts(samples: str, verify: str) -> dict[str, tuple[int, int, str]]:
    ver = {r["code"]: r["passed"] for r in read(verify)}
    rows = read(samples)
    out = collections.defaultdict(lambda: [0, 0, ""])
    for key, r in zip(problem_keys(rows), rows):
        d = out[key]
        d[0] += 1
        d[1] += int(bool(ver.get(r["code"])))
        d[2] = r["code"][: r["proof_offset"]]
    return {k: tuple(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir")
    ap.add_argument("--samples")
    ap.add_argument("--verify")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", required=True)
    ap.add_argument("--max_c", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cnt = base_counts(a.samples or f"{a.eval_dir}/base_minif2f.jsonl.gz", a.verify or f"{a.eval_dir}/verify_base.jsonl")
    ds = {r["name"]: r for r in read(a.data) if r["split"] == a.split}
    keep = sorted(k for k, (n, c, _) in cnt.items() if c <= a.max_c)
    rows = []
    for k in keep:
        n, c, head = cnt[k]
        r = ds[k]
        assert head == r["header"] + r["formal_statement"], k
        rows.append({"id": k, "base_n": n, "base_c": c, "header": r["header"], "statement": r["formal_statement"]})
    print(f"{len(cnt)} problems, {len(rows)} with base c <= {a.max_c}:",
          dict(collections.Counter(r["base_c"] for r in rows)))
    write(a.out, rows)


if __name__ == "__main__":
    main()
