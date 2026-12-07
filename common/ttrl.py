"""Test-time RL on one eval split (off unless the config has a `ttrl` block): the prompts are the split's own
problems, drawn each step with weight 1 while a problem has no verified proof and `solved_weight` after. Every
verified rollout, free or hinted, counts toward coverage, the set of problems with at least one proof. Coverage
and samples spent per problem are logged each step, next to what base sampling would cover with the same
per-problem budget (from a base counts file, see plan/diagnostics/ttrl/base_counts.py). State is rebuilt from
the run's rollout files on resume, so nothing extra has to be checkpointed.
"""
from __future__ import annotations

import collections
import glob
import gzip
import json
import os
from dataclasses import dataclass, field
from math import comb

import numpy as np

from common.data import eval_problems


@dataclass
class TtrlConfig:
    data: str = "/data/datasets/ds/minif2f.jsonl"
    split: str = "test"
    solved_weight: float = 0.1
    base_counts: dict = field(default_factory=dict)  # {name: path of {problem: {n, c, hn, hc}}}, one log column set each


@dataclass
class Coverage:
    n: dict = field(default_factory=lambda: collections.Counter())
    n_free: dict = field(default_factory=lambda: collections.Counter())
    first: dict = field(default_factory=dict)  # problem -> step of its first proof, any rollout
    first_free: dict = field(default_factory=dict)


def load_problems(cfg: TtrlConfig) -> list[dict]:
    """Hinted rollouts use the prompt ending at `:= by`, like the training prompts the openers were written for;
    free rollouts use the eval's E1 prompt, so they are the same sampler as the base eval."""
    free = {p["id"]: p for p in eval_problems(cfg.data, cfg.split, "E1")}
    return [{**p, "free_prompt": free[p["id"]]["prompt"]} for p in eval_problems(cfg.data, cfg.split, "E1nonl")]


def pick(problems: list[dict], cov: Coverage, k: int, seed: int, step: int, solved_weight: float) -> list[int]:
    w = np.array([solved_weight if p["id"] in cov.first else 1.0 for p in problems])
    rng = np.random.default_rng([seed, step, 7])
    return list(rng.choice(len(problems), size=min(k, len(problems)), replace=False, p=w / w.sum()))


def add(cov: Coverage, step: int, records) -> list[dict]:
    """records: (problem_id, opener, passed, code). Returns the proofs that are first for their problem."""
    new = []
    for pid, opener, passed, code in records:
        cov.n[pid] += 1
        if not opener:
            cov.n_free[pid] += 1
        if passed:
            if pid not in cov.first:
                cov.first[pid] = step
                new.append({"step": step, "problem_id": pid, "opener": opener, "code": code})
            if not opener and pid not in cov.first_free:
                cov.first_free[pid] = step
    return new


def rebuild(run_dir: str, upto: int) -> Coverage:
    cov = Coverage()
    for path in sorted(glob.glob(f"{run_dir}/rollouts/step_*.jsonl.gz")):
        step = int(os.path.basename(path)[5:10])
        if step > upto:
            continue
        with gzip.open(path, "rt") as f:
            rows = [json.loads(x) for x in f]
        add(cov, step, [(r["problem_id"], r.get("opener", ""), bool(r["verify"] and r["verify"]["passed"]), "")
                        for r in rows])
    return cov


def miss_prob(n_base: int, c_base: int, m: int) -> float:
    """P(no pass in m draws) from n_base base samples with c_base passes: unbiased when m <= n_base, plug-in beyond."""
    if m <= 0:
        return 1.0
    if m <= n_base:
        return comb(n_base - c_base, m) / comb(n_base, m)
    return (1.0 - c_base / n_base) ** m


def base_expected(base: dict, cov: Coverage, problems: list[str], name: str = "base") -> dict:
    """Expected base coverage at TTRL's per-problem budget: all of it as free draws, and the same free/hinted split
    with the base's hinted rate (hn, hc; plug-in, falls back to the free rate where a problem has no hinted data)."""
    free = mix = 0.0
    for p in problems:
        b, m, mf = base[p], cov.n[p], cov.n_free[p]
        free += 1.0 - miss_prob(b["n"], b["c"], m)
        hn, hc = (b["hn"], b["hc"]) if b.get("hn") else (b["n"], b["c"])
        mix += 1.0 - miss_prob(b["n"], b["c"], mf) * (1.0 - hc / hn) ** (m - mf)
    return {f"{name}_cov_matched": free, f"{name}_mix_cov_matched": mix}


def load_bases(cfg: TtrlConfig) -> dict:
    return {name: json.load(open(path)) for name, path in cfg.base_counts.items()}


def metrics(cov: Coverage, problems: list[str], bases: dict) -> dict:
    n = np.array([cov.n[p] for p in problems])
    m = {"coverage": len(cov.first), "coverage_free": len(cov.first_free), "samples_total": int(n.sum()),
         "samples_per_problem": float(n.mean()), "samples_unsolved_mean":
             float(np.mean([cov.n[p] for p in problems if p not in cov.first])) if len(cov.first) < len(problems) else 0.0}
    for name, base in bases.items():
        m.update(base_expected(base, cov, problems, name))
    return m


def write_state(run_dir: str, cov: Coverage, step: int):
    tmp = f"{run_dir}/coverage.json.tmp"
    json.dump({"step": step, "n": cov.n, "n_free": cov.n_free, "first": cov.first, "first_free": cov.first_free},
              open(tmp, "w"), indent=0, sort_keys=True)
    os.replace(tmp, f"{run_dir}/coverage.json")


def trim_found(path: str, upto: int):
    if not os.path.exists(path):
        return
    keep = [x for x in open(path) if x.strip() and json.loads(x)["step"] <= upto]
    with open(path + ".tmp", "w") as f:
        f.writelines(keep)
    os.replace(path + ".tmp", path)
