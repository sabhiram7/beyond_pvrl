"""Repair pilot numbers: per-attempt repair rate vs fresh rate per problem, matched-attempt and
matched-token pass@32 on MiniF2F-test (244 problems), and problems unlocked among the rare ones.

Strategy R(m) = m fresh samples, then 32-m repairs of failed ones if none passed. Its solve chance is
1 - P(m fresh all fail) * (1 - r)^(32-m), with r the problem's per-attempt repair rate. This treats
repairs as independent draws from the problem's repair pool (they are spread over many parents).
Token cost of a repair = generated tokens + w * (its prompt length - the fresh prompt length).

    python -m plan.repair.report --work <dir> --variants first all resume --out report.json
"""
from __future__ import annotations

import argparse
import collections
import json
from math import comb

from common.passk import pass_at_k
from plan.repair.io import read

N_ALL = 244


def fail_all(n: int, c: int, m: int) -> float:
    return 1.0 if m == 0 else comb(n - c, m) / comb(n, m)


def per_problem(rows: list[dict], ver: dict) -> dict:
    out = collections.defaultdict(lambda: {"n": 0, "c": 0, "gen": 0, "ctx": 0, "parents_hit": set()})
    for r in rows:
        d = out[r["problem_id"]]
        ok = bool(ver.get(r["code"], {}).get("passed"))
        d["n"] += 1
        d["c"] += ok
        d["gen"] += r["n_tokens"]
        d["ctx"] += r["prompt_tokens"] - r["fresh_prompt_tokens"]
        if ok:
            d["parents_hit"].add(r["parent_k"])
    return out


def solve_prob(f: dict, rep: dict, m: int, n_rep: float) -> float:
    r = rep["c"] / rep["n"] if rep["n"] else 0.0
    return 1 - fail_all(f["n"], f["c"], m) * (1 - r) ** n_rep


def variant_summary(problems: dict, rep: dict, w: float) -> dict:
    groups = collections.defaultdict(lambda: collections.defaultdict(float))
    for p, f in problems.items():
        d = rep.get(p, {"n": 0, "c": 0, "gen": 0, "ctx": 0, "parents_hit": set()})
        g = groups[f["group"]]
        g["problems"] += 1
        g["fresh_rate"] += f["c"] / f["n"]
        g["repair_rate"] += d["c"] / d["n"] if d["n"] else 0
        g["repair_attempts"] += d["n"]
        g["repair_passes"] += d["c"]
        g["solved_by_repair"] += d["c"] > 0
        g["expected_fresh_solved_same_n"] += 1 - fail_all(f["n"], f["c"], min(d["n"], f["n"]))
        base32 = pass_at_k(f["n"], f["c"], 32)
        for m in (8, 16, 24):
            g[f"d_pass32_attempts_m{m}"] += solve_prob(f, d, m, 32 - m) - base32
        best = max(range(1, 32), key=lambda m: solve_prob(f, d, m, 32 - m))
        g["d_pass32_attempts_best_m_per_problem"] += solve_prob(f, d, best, 32 - best) - base32
        if d["n"]:
            cost = (d["gen"] + w * d["ctx"]) / d["n"]
            n_tok = max(0.0, 16 * f["mean_tokens"] / cost)
            g["d_pass32_tokens_m16"] += solve_prob(f, d, 16, n_tok) - base32
            g["repair_cost_over_fresh"] += cost / f["mean_tokens"]
    out = {}
    for name, g in groups.items():
        k = g["problems"]
        out[name] = {"problems": int(k), "fresh_rate": round(g["fresh_rate"] / k, 4),
                     "repair_rate": round(g["repair_rate"] / k, 4),
                     "repair_attempts": int(g["repair_attempts"]), "repair_passes": int(g["repair_passes"]),
                     "solved_by_repair": int(g["solved_by_repair"]),
                     "expected_fresh_solved_same_n": round(g["expected_fresh_solved_same_n"], 2),
                     "repair_cost_over_fresh": round(g["repair_cost_over_fresh"] / k, 2)}
        for key in ("d_pass32_attempts_m8", "d_pass32_attempts_m16", "d_pass32_attempts_m24", "d_pass32_attempts_best_m_per_problem", "d_pass32_tokens_m16"):
            out[name][key + "_pp"] = round(100 * g[key] / N_ALL, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--variants", nargs="+", default=["first"])
    ap.add_argument("--ctx_weight", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    problems = json.load(open(f"{a.work}/problems.json"))
    report = {}
    for v in a.variants:
        rows = read(f"{a.work}/repairs_{v}.jsonl.gz")
        ver = {r["code"]: r for r in read(f"{a.work}/verify_{v}.jsonl")}
        rep = per_problem(rows, ver)
        report[v] = {"summary": variant_summary(problems, rep, a.ctx_weight),
                     "summary_ctx_free": variant_summary(problems, rep, 0.0),
                     "timeout_rate": round(sum(ver.get(r["code"], {}).get("timed_out", 0) for r in rows) / len(rows), 4),
                     "per_problem": {p: {"group": problems[p]["group"], "fresh": f"{problems[p]['c']}/{problems[p]['n']}",
                                         "repair": f"{d['c']}/{d['n']}", "parents_fixed": len(d["parents_hit"])}
                                     for p, d in sorted(rep.items())}}
        print(v, json.dumps(report[v]["summary"]), flush=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
