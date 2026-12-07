"""Picks how to split a 32-sample budget between free samples and strategy-hinted samples on MiniF2F-valid,
then applies exactly that split to MiniF2F-test. An allocation is (m, cells): 32 - m free samples plus
m / len(cells) samples from each hinted (opener, style) cell. Per problem, pass@32 under an allocation is
1 - miss(free, 32 - m) * prod miss(cell, m / k), each miss the unbiased C(n - c, j) / C(n, j). A problem with
no hinted samples gets only its free term. That is conservative, and used the same way on both splits
(only problems with base c <= 48/64 on valid, <= 3/64 on test, have hint cells). Cells are chosen greedily
on valid for every (m, k). The test number comes with a paired bootstrap CI against free pass@32.

    python -m plan.diagnostics.opener_test.alloc --valid valid.json --test test.json --menu strategy_menu.json --out alloc.json
where each of valid.json / test.json lists {"samples": [...], "verify": [...]} groups (see load_split).
"""
from __future__ import annotations

import argparse
import collections
import json
from math import comb

from common.passk import paired_bootstrap
from plan.diagnostics.opener_test.openers import prefill
from plan.diagnostics.opener_test.report import verdicts
from plan.repair.io import read

BUDGET = 32
MS = (4, 8, 12, 16)
KS = (1, 2, 4, 8)


def load_split(spec: dict) -> tuple[dict, dict]:
    """free[pid] = [n, c] and cells[pid][(opener, style)] = [n, c] over every (samples, verify) group."""
    free = collections.defaultdict(lambda: [0, 0])
    cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for g in spec["groups"]:
        ver = {}
        for v in g["verify"]:
            ver.update(verdicts(v))
        for path in g["samples"]:
            for r in read(path):
                if r["code"] not in ver:
                    continue
                o = r.get("opener", "free")
                d = free[r["problem_id"]] if o == "free" else cells[r["problem_id"]][(o, r["style"])]
                d[0] += 1
                d[1] += int(ver[r["code"]])
    return dict(free), {p: dict(v) for p, v in cells.items()}


def miss(n: int, c: int, j: int) -> float:
    if j <= 0:
        return 1.0
    if n < j:
        raise ValueError(f"need n >= {j}, have {n}")
    return 0.0 if n - c < j else comb(n - c, j) / comb(n, j)


def per_problem(free, cells, m: int, chosen: list) -> dict[str, float]:
    per = m // len(chosen) if chosen else 0
    spent = per * len(chosen)
    out = {}
    for pid, (n, c) in free.items():
        q = miss(n, c, BUDGET - spent)
        for cell in chosen:
            if pid in cells and cell in cells[pid]:
                q *= miss(*cells[pid][cell], per)
        out[pid] = 1 - q
    return out


def score(free, cells, m, chosen) -> float:
    vals = per_problem(free, cells, m, chosen)
    return 100 * sum(vals.values()) / len(vals)


def greedy(free, cells, m: int, k: int) -> list:
    pool = sorted({c for v in cells.values() for c in v})
    per = m // k
    chosen = []
    for _ in range(k):
        best = max((c for c in pool if c not in chosen),
                   key=lambda c: score(free, cells, per * (len(chosen) + 1), chosen + [c]))
        chosen.append(best)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--menu", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vf, vc = load_split(json.load(open(a.valid)))
    tf, tc = load_split(json.load(open(a.test)))
    print(f"valid: {len(vf)} problems, {len(vc)} with hint cells; test: {len(tf)} problems, {len(tc)} with hint cells")
    base_v = score(vf, vc, 0, [])
    grid = []
    for m in MS:
        for k in KS:
            if m % k or m // k > 16:
                continue
            ch = greedy(vf, vc, m, k)
            grid.append({"m": m, "k": k, "cells": ch, "valid": score(vf, vc, m, ch), "test": score(tf, tc, m, ch)})
    grid.sort(key=lambda g: -g["valid"])
    best = grid[0]
    t_alloc = per_problem(tf, tc, best["m"], best["cells"])
    t_free = per_problem(tf, tc, 0, [])
    ci = paired_bootstrap(t_alloc, t_free, sorted(tf))
    print(f"valid free 32: {base_v:.2f}")
    for g in grid:
        print(f"  m={g['m']:2d} k={g['k']} valid {g['valid']:.2f} test {g['test']:.2f}  {['/'.join(c) for c in g['cells']]}")
    print(f"chosen m={best['m']} k={best['k']}: valid {best['valid']:.2f} vs {base_v:.2f}; "
          f"test {100 * sum(t_alloc.values()) / len(t_alloc):.2f} vs free 32 {100 * sum(t_free.values()) / len(t_free):.2f}, "
          f"diff {100 * ci['diff']:.2f} pp [{100 * ci['lo']:.2f}, {100 * ci['hi']:.2f}]")
    menu = [{"opener": o, "style": s, "text": prefill(o, s)} for o, s in best["cells"]]
    json.dump(menu, open(a.menu, "w"), indent=1, ensure_ascii=False)
    json.dump({"valid_free32": base_v, "grid": [{**g, "cells": ["/".join(c) for c in g["cells"]]} for g in grid],
               "test_free32": 100 * sum(t_free.values()) / len(t_free), "test_chosen": 100 * sum(t_alloc.values()) / len(t_alloc),
               "test_diff_ci_pp": {k: 100 * v for k, v in ci.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
