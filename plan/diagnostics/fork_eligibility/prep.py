"""Builds fork prompts for the go/no-go test: for every fork-eligible failure in summary.json, the
original prompt (PREFIX + code up to the proof) plus the proof up to the first failed claim's value (trailing whitespace dropped), as
{id, prompt} lines that common.eval_generate --fmt train samples from.

    python -m plan.diagnostics.fork_eligibility.prep --summary gate/fork/summary.json \\
        --verified gate/out/verified.jsonl --out gate/fork/prompts.jsonl
"""
from __future__ import annotations

import argparse
import json

from common.code import PREFIX


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--verified", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    details = json.load(open(a.summary))["details"]
    samples = [json.loads(l) for l in open(a.verified)]
    with open(a.out, "w") as f:
        for d in details:
            s = samples[d["idx"]]
            prefix = s["completion"][: d["prefix_chars"]].rstrip()
            f.write(json.dumps({"id": f"{d['problem_id']}#{d['idx']}", "prompt": PREFIX + s["code"][: s["proof_offset"]] + prefix,
                                **{k: d[k] for k in ("problem_id", "idx", "all_fail_group", "n_unproved")}},
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(details)} fork prompts")


if __name__ == "__main__":
    main()
