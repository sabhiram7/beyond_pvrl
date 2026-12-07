"""The ceiling of the fork method on the eval sets: of the problems the base never solves at n=64, how
many have a certified plan (sorry-skeleton closes the goal) among the samples fork-at-inference looked
at, what the plan looks like (how much proof is left after the failed leaf), what the leaf failed on,
and how many of those problems the policy's own continuations rescued.

    python -m plan.diagnostics.why_flat.ceiling --eval_dir outputs/8x/outputs/eval --name base_forkinf
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re

CLOSERS = re.compile(r"^(linarith|nlinarith|norm_num|simp|simp_all|omega|positivity|exact|rfl|decide|aesop|"
                     r"field_simp|ring|ring_nf|tauto|assumption|trivial|norm_cast|exact_mod_cast|apply|rw|constructor|"
                     r"intro|refine|use|<;>|·|\.)")


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def split_leaf(prefix: str, rest: str) -> tuple[list[str], list[str]]:
    """Lines of the failed leaf's body and the lines after it, from the plan's indentation."""
    have_line = prefix.rstrip("\n").split("\n")[-1]
    ind = len(have_line) - len(have_line.lstrip(" "))
    lines = rest.split("\n")
    body, tail, in_body = [], [], True
    for ln in lines[1:] if lines and lines[0].strip() in ("by", "") else lines:
        if not ln.strip():
            continue
        li = len(ln) - len(ln.lstrip(" "))
        if in_body and li > ind:
            body.append(ln.strip())
        else:
            in_body = False
            tail.append(ln.strip())
    return body, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="outputs/8x/outputs/eval")
    ap.add_argument("--name", default="base_forkinf")
    ap.add_argument("--source", default="base")
    ap.add_argument("--datasets", nargs="+", default=["minif2f", "proofnet"])
    ap.add_argument("--show", type=int, default=0, help="print this many certified parents of never-solved problems")
    a = ap.parse_args()
    ver = {r["code"]: r for r in read(f"{a.eval_dir}/verify_{a.source}.jsonl")}
    fver = {r["code"]: r for r in read(f"{a.eval_dir}/verify_{a.name}.jsonl")}
    for ds in a.datasets:
        samples = read(f"{a.eval_dir}/{a.source}_{ds}.jsonl.gz")
        cnt = collections.defaultdict(lambda: [0, 0])
        for s in samples:
            cnt[s["problem_id"]][0] += 1
            cnt[s["problem_id"]][1] += int(ver.get(s["code"], {}).get("passed", False))
        never = {p for p, (n, c) in cnt.items() if c == 0}
        rare = {p for p, (n, c) in cnt.items() if 0 < c <= 3}
        work = f"{a.eval_dir}/work_{a.name}"
        plans = read(f"{work}/plans_{ds}.jsonl")
        msgs = {r["code"]: r for r in read(f"{work}/messages_{ds}.jsonl.gz")}
        forks = read(f"{work}/forks_{ds}.jsonl.gz")
        fork_ok = collections.defaultdict(bool)
        for f in forks:
            fork_ok[(f["trial"], f["problem_id"])] |= bool(fver.get(f["code"], {}).get("passed"))
        by_code = {(s["problem_id"], s["k"]): s for s in samples}
        print(f"\n===== {ds} ({a.name}): {len(cnt)} problems, never solved at n=64: {len(never)}, solved 1-3 times: {len(rare)}")
        for label, pset in (("never", never), ("rare", rare)):
            rows = [r for r in plans if r["problem_id"] in pset]
            cert = [r for r in rows if r["parents"]]
            probs_cert = {r["problem_id"] for r in cert}
            resc = {r["problem_id"] for r in cert if fork_ok[(r["trial"], r["problem_id"])]}
            tails, errs, trivial_tail, n_par = collections.Counter(), collections.Counter(), 0, 0
            body_len = []
            for r in cert:
                for par in r["parents"]:
                    n_par += 1
                    body, tail = split_leaf(par["prefix"], par["rest"])
                    body_len.append(len(body))
                    tails[min(len(tail), 4)] += 1
                    if len(tail) <= 1 and (not tail or CLOSERS.match(tail[0])):
                        trivial_tail += 1
                    s = by_code[(r["problem_id"], par["k"])]
                    m = msgs.get(s["code"], {})
                    err = next((x["text"].split("\n")[0][:40] for x in m.get("messages", []) if x["severity"] == "error"), "?")
                    errs[err] += 1
            print(f"  [{label}] (trial, problem) pairs: {len(rows)}, with a certified parent: {len(cert)} "
                  f"({100 * len(cert) / max(1, len(rows)):.0f}%), distinct problems certified: {len(probs_cert)}/{len(pset)}, "
                  f"rescued by the policy's forks: {len(resc)} problems {sorted(resc)}")
            print(f"    certified parents: {n_par}; top-level tactics after the failed leaf: "
                  + ", ".join(f"{k}{'+' if k == 4 else ''}: {v}" for k, v in sorted(tails.items()))
                  + f"; leaf is followed by at most one closer: {trivial_tail} ({100 * trivial_tail / max(1, n_par):.0f}%)"
                  + f"; leaf body lines median {sorted(body_len)[len(body_len) // 2] if body_len else 0}")
            print("    first error in the parent: " + ", ".join(f"{k!r}: {v}" for k, v in errs.most_common(8)))
        if a.show:
            shown = 0
            for r in plans:
                if r["problem_id"] in never and r["parents"] and shown < a.show:
                    par = r["parents"][0]
                    s = by_code[(r["problem_id"], par["k"])]
                    print(f"\n--- {r['problem_id']} (trial {r['trial']}, k={par['k']})\n{s['code'].split('theorem', 1)[1][:400]}")
                    print(f"[PREFIX]{par['prefix']}\n[REST]{par['rest'][:600]}")
                    shown += 1


if __name__ == "__main__":
    main()
