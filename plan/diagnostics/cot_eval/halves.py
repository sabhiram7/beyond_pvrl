"""Splits a samples file into two halves by problem (alternate problems in sorted order), so two verify clients
can share the Lean pool.   python -m plan.diagnostics.cot_eval.halves <samples.gz> <a.gz> <b.gz>"""
import gzip
import json
import sys

from common.passk import problem_keys


def main(src, a, b):
    rows = [json.loads(x) for x in gzip.open(src, "rt")]
    keys = problem_keys(rows)
    half = set(sorted(set(keys))[::2])
    for path, want in ((a, True), (b, False)):
        with gzip.open(path, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r, k in zip(rows, keys) if (k in half) == want)


if __name__ == "__main__":
    main(*sys.argv[1:])
