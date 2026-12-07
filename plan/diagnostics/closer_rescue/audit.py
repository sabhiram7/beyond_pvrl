"""Prints N randomly chosen fully rescued proofs as a line diff against the failed original, with the
closers that work alone, so they can be read by hand. Also checks that the statement is untouched.

    python -m plan.diagnostics.closer_rescue.audit --out DIR [--n 15] [--seed 0]"""
from __future__ import annotations

import argparse
import difflib
import random

from plan.diagnostics.closer_rescue.closers import portfolio
from plan.diagnostics.closer_rescue.load import read_jsonl
from plan.diagnostics.closer_rescue.rewrite import all_with
from plan.diagnostics.closer_rescue.spots import failing_spots


def show(v: dict, r: dict, solo: list[dict]) -> str:
    code, off = v["code"], v["proof_offset"]
    spots = failing_spots(code, off, v["res"]["messages"], v["res"]["tactics"])[0]
    new = all_with(code, spots, portfolio())
    ok = [s["closer"] for s in solo if s["idx"] == r["idx"] and s["variant"] == "A" and s["ok"]]
    diff = "\n".join(difflib.unified_diff(code[off:].splitlines(), new[off:].splitlines(), lineterm="", n=2))
    head = f"=== idx {r['idx']} {r['problem_id']} statement_untouched={new[:off] == code[:off]} alone={ok}"
    errs = "\n".join("ERR " + s["error"].split("\n")[0][:100] for s in r["spots"])
    return f"{head}\n{errs}\n{diff}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    vrows = {v["idx"]: v for v in read_jsonl(f"{a.out}/verified.jsonl")}
    rescue = [r for r in read_jsonl(f"{a.out}/rescue.jsonl") if r["A"] and r["A"]["passed"]]
    solo = read_jsonl(f"{a.out}/solo.jsonl")
    for r in random.Random(a.seed).sample(rescue, min(a.n, len(rescue))):
        print(show(vrows[r["idx"]], r, solo))


if __name__ == "__main__":
    main()
