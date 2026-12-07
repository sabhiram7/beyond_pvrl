"""Tests candidate plan signals on saved 8x rollouts. Part A: fork sets give an unbiased value of a prefix (the
sibling continuations' pass rate), so we regress that on features of the prefix's claim, net of problem difficulty.
Part B: per prompt, does the opening, the first claim, or agreement with other samples predict the outcome of a
whole rollout, measured within problem by pairwise AUC against a shuffled null. No Lean.

    python -m hard.test_signals --runs ... --train ... --pooled ...
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from os.path import commonprefix

import numpy as np

from common.code import cut_proof, split_prompt
from common.data import load_jsonl
from hard import plan_signals as ps

_probs: dict = {}
_heads: dict = {}


def _init(train):
    global _probs, _heads
    parts = {r["id"]: split_prompt(r["prompt"]) for r in load_jsonl(train)}
    _probs = {i: p[1] for i, p in parts.items()}
    _heads = {i: (p[0] + p[1]).count("\n") for i, p in parts.items()}


def fork_sets(path: str) -> list[dict]:
    with gzip.open(path, "rt") as f:
        rows = [json.loads(x) for x in f]
    sets = collections.defaultdict(list)
    for r in rows:
        sets[(r["problem_id"], r["parent"])].append(r)
    out = []
    for (pid, _), fs in sets.items():
        pre = commonprefix([cut_proof(r["completion"]) for r in fs])
        st = _probs[pid]
        goal = ps.theorem_parts(st)[1]
        cs = ps.claims(pre + " := ")
        if not cs:
            continue
        leaf = cs[-1][1]
        earlier = [c for _, c in cs[:-1]]
        out.append({"id": pid, "v": float(np.mean([bool((r["verify"] or {}).get("passed")) for r in fs])),
                    "vac": ps.restates_goal(leaf, goal), "nov": ps.novelty(leaf, st), "cx": ps.complexity_ratio(leaf, goal),
                    "n_real": sum(not ps.restates_goal(c, goal) and ps.novelty(c, st) > 0 for c in earlier),
                    "lines": pre.count("\n"), "opening": ps.opening(pre, 2) if len(ps.heads(pre)) >= 2 else "",
                    "first": ps.norm(cs[0][1])})
    return out


def rollout_features(path: str) -> list[tuple]:
    with gzip.open(path, "rt") as f:
        rows = [json.loads(x) for x in f]
    out = []
    for r in rows:
        v = r.get("verify") or {}
        ok = int(bool(v.get("passed")))
        st = _probs[r["problem_id"]]
        goal = ps.theorem_parts(st)[1]
        proof = cut_proof(r["completion"])
        cs = ps.claims(proof)
        first = cs[0][1] if cs else ""
        prefix_lines = _heads[r["problem_id"]]
        err = None if ok else ps.first_error_offset(proof, v.get("messages") or [], prefix_lines)
        timed = bool(v.get("timed_out"))
        ends = [c[0] for c in cs[1:]] + [len(proof) + 1]
        proved = [ps.norm(c) for (o, c), e in zip(cs, ends) if not timed and (ok or (err is not None and e <= err))]
        early = [ps.norm(c) for _, c in cs[:3]]
        out.append((r["problem_id"], ok, ps.opening(proof), ps.norm(first), int(bool(first) and ps.restates_goal(first, goal)),
                    ps.novelty(first, st) if first else 0.0, ps.complexity_ratio(first, goal) if first else 0.0,
                    early, len([c for c in proved if not ps.restates_goal(c, goal)]), proved))
    return out


def rate_bin(p: float) -> str:
    return "0" if p == 0 else "(0,.1)" if p < .1 else "[.1,.25)" if p < .25 else "[.25,.75)" if p < .75 else ">=.75"


def boot(values, ids, n=500, seed=0):
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for v, i in zip(values, ids):
        by[i].append(v)
    keys = list(by)
    means = [v for v in (np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(n))]
    return float(np.mean(values)), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def part_a(sets: list[dict], rate: dict):
    print("\nA. Fork value V of a certified prefix, by feature of its leaf claim, net of problem pass rate [mean 95% CI over problems]")
    for s in sets:
        s["bin"], s["net"] = rate_bin(rate[s["id"]]), s["v"] - rate[s["id"]]
    for name, sel in (("all", sets), ("rate<.25", [s for s in sets if rate[s["id"]] < .25]),
                      ("rate<.1", [s for s in sets if rate[s["id"]] < .1])):
        print(f"-- {name}: {len(sel)} fork sets on {len({s['id'] for s in sel})} prompts, mean V {np.mean([s['v'] for s in sel]):.3f}, "
              f"any-pass {np.mean([s['v'] > 0 for s in sel]):.3f}")
        tiles = np.quantile([s["nov"] for s in sel], [.5]) if sel else [0]
        for label, f in (("restates goal", lambda s: s["vac"]), ("non-vacuous", lambda s: not s["vac"]),
                         ("non-vac, novelty>0", lambda s: not s["vac"] and s["nov"] > 0),
                         ("non-vac, novelty=0", lambda s: not s["vac"] and s["nov"] == 0),
                         ("non-vac, shorter than goal", lambda s: not s["vac"] and s["cx"] < .7),
                         ("non-vac, longer than goal", lambda s: not s["vac"] and s["cx"] >= 1.),
                         ("0 earlier real claims", lambda s: s["n_real"] == 0), ("1-2 earlier real", lambda s: 1 <= s["n_real"] <= 2),
                         ("3+ earlier real", lambda s: s["n_real"] >= 3)):
            x = [s for s in sel if f(s)]
            if len(x) > 20:
                m, lo, hi = boot([s["net"] for s in x], [s["id"] for s in x])
                print(f"   {label:28s} n {len(x):5d}  V {np.mean([s['v'] for s in x]):.3f}  net {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        y = np.array([s["v"] for s in sel])
        for key in ("nov", "cx", "n_real"):
            print(f"   within-problem rank corr V~{key}: {within_corr(sel, key):+.3f}")


def within_corr(sel, key):
    by = collections.defaultdict(list)
    for s in sel:
        by[s["id"]].append(s)
    xs, ys = [], []
    for g in by.values():
        if len(g) < 2:
            continue
        mx, my = np.mean([float(s[key]) for s in g]), np.mean([s["v"] for s in g])
        xs += [float(s[key]) - mx for s in g]
        ys += [s["v"] - my for s in g]
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 and np.std(xs) > 0 and np.std(ys) > 0 else float("nan")


def auc(score: np.ndarray, ok: np.ndarray) -> float | None:
    if ok.all() or not ok.any():
        return None
    a, b = score[ok], score[~ok]
    return float(((a[:, None] > b[None, :]) + .5 * (a[:, None] == b[None, :])).mean())


def crossfit_value(rows: list, key: int, ok: np.ndarray, rng, alpha: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Value of each sample's key learned from the other half of the prompt's samples, smoothed to the prompt mean.
    Returns scores and labels of the held-out half only, so a sample never contributes to its own score."""
    idx = rng.permutation(len(rows))
    fit, test = idx[: len(idx) // 2], idx[len(idx) // 2:]
    tot, cnt = collections.Counter(), collections.Counter()
    for i in fit:
        tot[rows[i][key]] += ok[i]
        cnt[rows[i][key]] += 1
    mean = ok[fit].mean()
    return np.array([(tot[rows[i][key]] + alpha * mean) / (cnt[rows[i][key]] + alpha) for i in test]), ok[test]


def mean_auc(sel: dict, score) -> tuple[float, int]:
    """Mean within-prompt AUC; `score(rows)` returns (scores, labels)."""
    out = []
    for rows in sel.values():
        x = score(rows)
        if x is not None:
            a = auc(*x)
            if a is not None:
                out.append(a)
    return float(np.mean(out)) if out else float("nan"), len(out)


def labels(rows) -> np.ndarray:
    return np.array([r[1] for r in rows], dtype=bool)


def part_b(rows: list[tuple], rate: dict):
    print("\nB. Within-prompt AUC for the rollout's own pass (0.5 = no signal), shuffled-label null in (). Value signals are cross-fitted.")
    by = collections.defaultdict(list)
    for r in rows:
        by[r[0]].append(r)
    rng = np.random.default_rng(0)
    for name, lo, hi in (("0<rate<.1", 1e-9, .1), (".1<=rate<.25", .1, .25), (".25<=rate<.75", .25, .75)):
        sel = {k: v for k, v in by.items() if lo <= rate[k] < hi}
        print(f"-- {name}: {len(sel)} prompts, {sum(map(len, sel.values()))} rollouts")
        for t, key in (("opening strategy value", 2), ("first claim value", 3)):
            a = np.mean([mean_auc(sel, lambda rs: crossfit_value(rs, key, labels(rs), rng))[0] for _ in range(3)])
            null = np.mean([mean_auc(sel, lambda rs: crossfit_value(rs, key, rng.permutation(labels(rs)), rng))[0] for _ in range(3)])
            print(f"   {t:32s} AUC {a:.3f} (null {null:.3f})")
        feats = {"first claim not goal restated": lambda rs: 1.0 - np.array([r[4] for r in rs], float),
                 "first claim novelty": lambda rs: np.array([r[5] for r in rs], float),
                 "first claim shorter": lambda rs: -np.array([r[6] for r in rs], float),
                 "claim agreement (first claim)": agreement, "claims proved by other samples": others_proved,
                 "own proved claims before error": lambda rs: np.array([r[8] for r in rs], float)}
        for t, f in feats.items():
            a, n = mean_auc(sel, lambda rs: (f(rs), labels(rs)))
            null = mean_auc(sel, lambda rs: (f(rs), rng.permutation(labels(rs))))[0]
            print(f"   {t:32s} AUC {a:.3f} (null {null:.3f}) on {n} prompts")


def agreement(rs):
    """Number of other samples of the prompt whose first claim is this one (consensus without any outcome)."""
    c = collections.Counter(r[3] for r in rs if r[3])
    return np.array([c[r[3]] - 1 if r[3] else 0 for r in rs], float)


def others_proved(rs):
    """Share of a sample's first claims that some other sample of the prompt proved."""
    who = collections.defaultdict(set)
    for i, r in enumerate(rs):
        for c in r[9]:
            who[c].add(i)
    out = []
    for i, r in enumerate(rs):
        cl = r[7]
        out.append(np.mean([bool(who.get(c, set()) - {i}) for c in cl]) if cl else 0.0)
    return np.array(out, float)


def part_c(sets: list[dict], rows: list[tuple], rate: dict):
    """Is the opening's value, learned from plain samples of the prompt, confirmed by fresh continuations of that prefix?"""
    print("\nC. Fork value V of a prefix by the value of its opening / first claim, learned only from plain samples")
    tables = {2: collections.defaultdict(lambda: [0, 0]), 3: collections.defaultdict(lambda: [0, 0])}
    for r in rows:
        for key in (2, 3):
            t = tables[key][(r[0], r[key])]
            t[0] += 1
            t[1] += r[1]
    for name, key, field in (("opening", 2, "opening"), ("first claim", 3, "first")):
        for label, lo, hi in (("rate<.1", 0, .1), (".1-.25", .1, .25), (".25-.75", .25, .75)):
            sel = []
            for s in sets:
                if not s[field] or not lo <= rate[s["id"]] < hi:
                    continue
                n, c = tables[key].get((s["id"], s[field]), (0, 0))
                if n < 4:
                    continue
                s = dict(s, val=(c + 2 * rate[s["id"]]) / (n + 2) - rate[s["id"]])
                sel.append(s)
            if len(sel) < 30:
                continue
            rng = np.random.default_rng(0)
            by = collections.defaultdict(list)
            for s in sel:
                by[s["id"]].append(s)
            keys = list(by)
            cs = [within_corr([s for k in rng.choice(keys, len(keys)) for s in by[k]], "val") for _ in range(200)]
            ci = np.nanquantile(cs, [.025, .975])
            hi_v = [s for s in sel if s["val"] > 0]
            lo_v = [s for s in sel if s["val"] <= 0]
            print(f"   {name:12s} {label:8s} n {len(sel):5d} within-prompt corr {within_corr(sel, 'val'):+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  "
                  f"V | value>0 {np.mean([s['v'] for s in hi_v]):.3f} (n {len(hi_v)})  V | value<=0 {np.mean([s['v'] for s in lo_v]):.3f} (n {len(lo_v)})")


def coverage(rows: list[tuple], rate: dict):
    """How often a failed rollout's first claim or opening also appears in a passing rollout of its prompt: the share
    of failures that a stored per-prompt value could reach, which is what would give signal in an all-fail group."""
    print("\nD. Reach of a stored value table: failed rollouts whose key occurs in some pass of the prompt")
    for label, lo, hi in (("rate<.1", 1e-9, .1), (".1-.25", .1, .25), (".25-.75", .25, .75)):
        sel = [r for r in rows if lo <= rate[r[0]] < hi]
        for name, key in (("opening", 2), ("first claim", 3)):
            passed = {(r[0], r[key]) for r in sel if r[1] and r[key]}
            fails = [r for r in sel if not r[1] and r[key]]
            print(f"   {label:8s} {name:12s} {np.mean([(r[0], r[key]) in passed for r in fails]):.3f} of {len(fails)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    rate = {r["id"]: r["passes"] / r["n"] for r in load_jsonl(a.pooled)}
    forks = [f for arm in ("ours_s0", "ours_s1") for f in sorted(glob.glob(f"{a.runs}/{arm}/rollouts/forks_*.jsonl.gz"))]
    steps = [f for arm in ("grpo_s0", "grpo_s1", "pvrl_s0", "pvrl_s1", "ours_s0", "ours_s1", "randfork_s0", "grpotok_s0")
             for f in sorted(glob.glob(f"{a.runs}/{arm}/rollouts/step_*.jsonl.gz"))]
    with ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.train,)) as ex:
        sets = [s for x in ex.map(fork_sets, forks) for s in x]
        rows = [r for x in ex.map(rollout_features, steps, chunksize=4) for r in x]
    part_a(sets, rate)
    part_b(rows, rate)
    part_c(sets, rows, rate)
    coverage(rows, rate)


if __name__ == "__main__":
    main()
