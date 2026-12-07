"""Turns the pipeline's jsonl outputs into the headline numbers: rescue rates, per-closer
breakdown, the cross-tab against the gate's categories, newly solved problems and CPU cost."""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict

from plan.diagnostics.closer_rescue.categories import category
from plan.diagnostics.closer_rescue.closers import CLOSERS


def pct(a: int, b: int) -> float | None:
    return round(100 * a / b, 1) if b else None


def error_class(text: str) -> str:
    first = text.split("\n")[0]
    for key in ("linarith failed", "unsolved goals", "omega", "positivity", "simp", "type mismatch", "unknown",
                "no goals", "nlinarith", "aesop", "rewrite", "failed to synthesize", "invalid", "ring_nf", "norm_num"):
        if key in first:
            return key
    return "other"


def cat_of(r: dict, gate: list[dict]) -> str:
    g = gate[r["idx"]]
    if g["problem_id"] != r["problem_id"]:
        return "mismatch"
    return "gate_passed" if g["passed"] else category(g)


def headline(vrows: list[dict], rescue: list[dict], gate: list[dict]) -> dict:
    rescued = [r for r in rescue if r["A"] and r["A"]["passed"]]
    with_spots = [r for r in rescue if r["spots"]]
    spots = sum(len(r["spots"]) for r in rescue)
    closed = sum(b["closed"] for r in rescue for b in r["B"])
    return {"samples": len(vrows), "failed": len(rescue), "failed_with_spots": len(with_spots),
            "failed_no_spots": len(rescue) - len(with_spots),
            "failed_with_unlocalised_error": sum(r["lost_errors"] > 0 for r in rescue),
            "orig_timeouts": sum(r["orig_timed_out"] for r in rescue),
            "A_rescued": len(rescued), "A_pct_of_failed": pct(len(rescued), len(rescue)),
            "A_pct_of_localised": pct(len(rescued), len(with_spots)),
            "spots": spots, "B_closed": closed, "B_pct": pct(closed, spots),
            "A_unrescued_but_all_spots_B_closed": sum(
                1 for r in rescue if r["B"] and all(b["closed"] for b in r["B"]) and not (r["A"] and r["A"]["passed"]))}


def per_closer(solo: list[dict]) -> dict:
    out = {}
    for variant in ("A", "B"):
        units = defaultdict(dict)
        for s in solo:
            if s["variant"] == variant:
                units[(s["idx"], s["spot"])][s["closer"]] = s["ok"]
        alone = Counter()
        unique = Counter()
        none_alone = 0
        for u in units.values():
            ok = [c for c, v in u.items() if v]
            alone.update(ok)
            if len(ok) == 1:
                unique[ok[0]] += 1
            none_alone += not ok
        out[variant] = {"units": len(units), "alone": {c: alone[c] for c in CLOSERS},
                        "only_this_closer": {c: unique[c] for c in CLOSERS},
                        "no_single_closer_works_alone": none_alone}
    return out


def crosstab(rescue: list[dict], gate: list[dict]) -> dict:
    rows = defaultdict(lambda: Counter())
    for r in rescue:
        c = cat_of(r, gate)
        rows[c]["failed"] += 1
        rows[c]["A"] += bool(r["A"] and r["A"]["passed"])
        rows[c]["spots"] += len(r["spots"])
        rows[c]["B"] += sum(b["closed"] for b in r["B"])
        rows[c]["no_spots"] += not r["spots"]
    return {c: dict(v) | {"A_pct": pct(v["A"], v["failed"]), "B_pct": pct(v["B"], v["spots"])}
            for c, v in rows.items()}


def newly_solved(vrows: list[dict], rescue: list[dict]) -> dict:
    solved = defaultdict(int)
    problems = set()
    for v in vrows:
        problems.add(v["problem_id"])
        solved[v["problem_id"]] += bool(v["res"]["passed"])
    unsolved = {p for p in problems if solved[p] == 0}
    hit = {r["problem_id"] for r in rescue if r["A"] and r["A"]["passed"] and r["problem_id"] in unsolved}
    return {"problems": len(problems), "solved_by_base": len(problems) - len(unsolved),
            "unsolved_by_base": len(unsolved), "newly_solved": len(hit),
            "rescued_samples_on_unsolved": sum(1 for r in rescue if r["A"] and r["A"]["passed"]
                                                 and r["problem_id"] in unsolved)}


def cpu_cost(rescue: list[dict], solo: list[dict]) -> dict:
    per = []
    for r in rescue:
        t = (r["A"]["seconds"] if r["A"] else 0.0) + sum(b["seconds"] for b in r["B"])
        per.append(t)
    solo_s = sum(s["seconds"] for s in solo)
    return {"mean_A_plus_B_s": round(statistics.mean(per), 2), "median_A_plus_B_s": round(statistics.median(per), 2),
            "total_A_plus_B_s": round(sum(per)), "solo_total_s": round(solo_s),
            "mean_A_s": round(statistics.mean(r["A"]["seconds"] for r in rescue if r["A"]), 2),
            "mean_orig_compile_s": round(statistics.mean(r["orig_seconds"] for r in rescue), 2),
            "A_timeouts": sum(bool(r["A"] and r["A"]["timed_out"]) for r in rescue),
            "B_timeouts": sum(b["timed_out"] for r in rescue for b in r["B"])}


def by_error_class(rescue: list[dict]) -> dict:
    tot, ok = Counter(), Counter()
    for r in rescue:
        for sp, b in zip(r["spots"], r["B"]):
            k = error_class(sp["error"])
            tot[k] += 1
            ok[k] += b["closed"]
    return {k: {"spots": tot[k], "closed": ok[k], "pct": pct(ok[k], tot[k])} for k in tot}
