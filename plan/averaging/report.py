"""pass@{1,32,64} (strict) of the averaged adapters next to the base and the single 8x arms, with paired
bootstrap 95% CIs against the base, the same way as common/launch/collect_results.py. Verdicts are
pooled by code over both eval dirs, as the 8x table does.

    python -m plan.averaging.report --dataset minif2f --eval8x DIR --eval DIR [--out results.md]
"""
from __future__ import annotations

import argparse
import glob
import os

from common.launch.collect_results import DATASETS, counts, read
from common.passk import mean_pass, paired_bootstrap, per_problem

KS = (1, 32, 64)


def verdicts(dirs: list[str]) -> dict:
    out = {}
    for d in dirs:
        for p in glob.glob(f"{d}/verify_*.jsonl"):
            out.update({r["code"]: r["passed"] for r in read(p)})
    return out


def rows(models: dict, passed: dict, n_problems: int, ref: str = "base") -> list[dict]:
    cts = {m: counts(s, passed) for m, s in models.items()}
    problems = sorted({p for c in cts.values() for p in c})
    problems += [f"__missing_{i}" for i in range(n_problems - len(problems))]
    out = []
    for m, c in cts.items():
        r = {"model": m, "verified": sum(v[0] for v in c.values()), "samples": len(models[m])}
        for k in KS:
            r[f"pass@{k}"] = round(100 * mean_pass(c, k, problems), 2)
            if m != ref:
                b = paired_bootstrap(per_problem(c, k), per_problem(cts[ref], k), problems)
                r[f"d@{k}"] = [round(100 * b[x], 2) for x in ("diff", "lo", "hi")]
        out.append(r)
    return out


def table(rs: list[dict]) -> str:
    cols = ["model", "pass@1", "d@1", "pass@32", "d@32", "pass@64", "d@64", "verified", "samples"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rs]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="minif2f")
    ap.add_argument("--eval8x", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--arms", default="base,pvrl_s0,pvrl_s1,ours_s0,grpo_s0")
    ap.add_argument("--variants", help="comma list; default every <variant>_<dataset> file in --eval")
    ap.add_argument("--out")
    a = ap.parse_args()
    ds = a.dataset
    models = {m: read(f"{a.eval8x}/{m}_{ds}.jsonl.gz") for m in a.arms.split(",")}
    for f in sorted(glob.glob(f"{a.eval}/*_{ds}.jsonl.gz")):
        v = os.path.basename(f)[: -len(f"_{ds}.jsonl.gz")]
        if a.variants is None or v in a.variants.split(","):
            models[v] = read(f)
    t = table(rows(models, verdicts([a.eval8x, a.eval]), DATASETS[ds]))
    if a.out:
        with open(a.out, "w") as f:
            f.write(t)
    print(t)


if __name__ == "__main__":
    main()
