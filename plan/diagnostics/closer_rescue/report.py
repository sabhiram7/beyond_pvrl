"""Prints all the numbers for research/closer_rescue.md as json.

    python -m plan.diagnostics.closer_rescue.report --out DIR --gate-rows rows.jsonl"""
from __future__ import annotations

import argparse
import json

from plan.diagnostics.closer_rescue.load import read_jsonl
from plan.diagnostics.closer_rescue.stats import (by_error_class, cpu_cost, crosstab, headline, newly_solved,
                                                  per_closer)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-rows", required=True)
    a = ap.parse_args()
    vrows = read_jsonl(f"{a.out}/verified.jsonl")
    rescue = read_jsonl(f"{a.out}/rescue.jsonl")
    solo = read_jsonl(f"{a.out}/solo.jsonl")
    gate = read_jsonl(a.gate_rows)
    res = {"headline": headline(vrows, rescue, gate), "per_closer": per_closer(solo),
           "crosstab": crosstab(rescue, gate), "newly_solved": newly_solved(vrows, rescue),
           "cpu": cpu_cost(rescue, solo), "by_error_class": by_error_class(rescue)}
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
