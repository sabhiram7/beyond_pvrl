"""Collects every evaluated model of the 8x window into one results file: pass@{1,8,32} (strict) per
dataset, and paired bootstrap 95% CIs of pass@1, pass@8 and pass@32 against the base model and against PVRL.
Reads <eval>/<model>_<ds>.jsonl.gz samples and the <eval>/verify_<model>.jsonl caches.

    python common/launch/collect_results.py /data/outputs/eval /data/outputs/results_8x
"""
from __future__ import annotations

import collections
import glob
import gzip
import json
import os
import sys

from common.passk import mean_pass, paired_bootstrap, per_problem, problem_keys

DATASETS = {"minif2f": 244, "proofnet": 186}
KS = (1, 8, 32)
REFS = ("base", "pvrl_s0")


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def verdicts(e):
    out = {}
    for p in glob.glob(f"{e}/verify_*.jsonl"):
        out.update({r["code"]: r["passed"] for r in read(p)})
    return out


def counts(samples, passed):
    c = collections.defaultdict(lambda: [0, 0])
    for key, s in zip(problem_keys(samples), samples):
        if s["code"] in passed:
            c[key][0] += 1
            c[key][1] += int(passed[s["code"]])
    return {p: tuple(v) for p, v in c.items()}


def main(e, out):
    passed = verdicts(e)
    rows = []
    for ds, n_problems in DATASETS.items():
        files = sorted(glob.glob(f"{e}/*_{ds}.jsonl.gz"))
        models = {os.path.basename(f)[: -len(f"_{ds}.jsonl.gz")]: read(f) for f in files}
        cts = {m: counts(s, passed) for m, s in models.items()}
        problems = sorted({p for c in cts.values() for p in c})
        problems += [f"__missing_{i}" for i in range(n_problems - len(problems))]
        for m, c in cts.items():
            row = {"model": m, "dataset": ds, "samples": len(models[m]), "verified": sum(v[0] for v in c.values())}
            n_min = min((v[0] for v in c.values()), default=0)
            row.update({f"pass@{k}": round(100 * mean_pass(c, k, problems), 2) for k in KS if k <= n_min})
            for ref in REFS:
                if ref in cts and ref != m:
                    for k in KS:
                        if k <= n_min:
                            b = paired_bootstrap(per_problem(c, k), per_problem(cts[ref], k), problems)
                            row[f"d@{k}_vs_{ref}"] = [round(100 * b[x], 2) for x in ("diff", "lo", "hi")]
            rows.append(row)
    with open(f"{out}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    cols = ["model", "dataset", "pass@1", "pass@8", "pass@32", "d@1_vs_base", "d@8_vs_base", "d@32_vs_base",
            "d@8_vs_pvrl_s0", "d@32_vs_pvrl_s0", "verified", "samples"]
    with open(f"{out}.md", "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in sorted(rows, key=lambda r: (r["dataset"], r["model"])):
            f.write("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n")
    print(open(f"{out}.md").read())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
