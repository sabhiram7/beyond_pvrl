"""Fork-at-inference at a matched call budget (research/headline_v2.md §D). From a model's eval samples
(n per problem), each trial uses B calls per problem: B/2 whole proofs first; if none passes, the
remaining B/2 calls go to forks of the certified failures among them (plan prefix up to the first
unproved claim kept, the policy restarts there), round-robin over up to --max_parents parents, or, when
no failure is certified, to B/2 more whole proofs. The plain arm of the same trial is the B whole
proofs, so the two are exactly paired. Trials use disjoint slices of the n samples (n // B trials).

Writes <eval>/<name>_t<i>_<ds>.jsonl.gz (B records per problem, read by collect_results.py; only its
pass@B column is meaningful) with verdicts in <eval>/verify_<name>.jsonl, and <eval>/<name>_summary.json.

    python -m plan.baselines.fork_infer --eval_dir /data/outputs/eval --source base --name base_forkinf \\
        [--adapter DIR] [--budget 32] [--datasets minif2f proofnet] [--limit N] [--fake_gen]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from common.code import build_code, cut_proof, split_prompt
from common.data import eval_problems
from common.types import Rollout
from plan.baselines.forks import certify, fork_jobs, generate
from plan.baselines.io import DATASETS, by_problem, read, verdicts, verify_into, write

TIMEOUT = 60.0


def trials(samples: list[dict], budget: int) -> list[tuple[list[dict], list[dict]]]:
    half = budget // 2
    return [(samples[t * budget: t * budget + half], samples[t * budget + half: (t + 1) * budget])
            for t in range(len(samples) // budget)]


def ok(ver: dict, s: dict) -> bool:
    return bool(ver.get(s["code"], {}).get("passed"))


def run_dataset(a, ds: str, ver: dict, verifier, work: str) -> dict:
    probs = {p["id"]: p for p in eval_problems(f"{a.data_dir}/{ds}.jsonl", "test", "E1")}
    samples = by_problem(read(f"{a.eval_dir}/{a.source}_{ds}.jsonl.gz"))
    pids = sorted(samples)[: a.limit] if a.limit else sorted(samples)
    missing = sum(1 for p in pids for s in samples[p] if s["code"] not in ver)
    print(f"{ds}: {len(pids)} problems, {missing} samples without a verdict (counted as failed)", flush=True)
    tr = {p: trials(samples[p], a.budget) for p in pids}
    n_trials = min(len(v) for v in tr.values())

    unsolved = [(t, p) for p in pids for t in range(n_trials) if not any(ok(ver, s) for s in tr[p][t][0])]
    fails = [s for t, p in unsolved for s in tr[p][t][0] if not ok(ver, s)]
    msgs = verify_into(verifier, f"{work}/messages_{ds}.jsonl.gz",
                       [(s["code"], s["proof_offset"]) for s in fails], TIMEOUT, keep_messages=True)

    plan_path = f"{work}/plans_{ds}.jsonl"
    if not os.path.exists(plan_path):
        groups = {(t, p): [s for s in tr[p][t][0] if not ok(ver, s)] for t, p in unsolved}
        write(plan_path, certify(groups, msgs, verifier, a.max_certify, a.max_parents))
    plans = {(r["trial"], r["problem_id"]): r["parents"] for r in read(plan_path)}

    fork_path = f"{work}/forks_{ds}.jsonl.gz"
    if not os.path.exists(fork_path):
        jobs = fork_jobs(plans, tr, probs, a.budget // 2, a.seed)
        outs = generate(jobs, a)
        rows = []
        for j, out in zip(jobs, outs):
            p = probs[j["problem_id"]]
            for i, (text, n_tok, trunc) in enumerate(out):
                full = j["prefix"] + text
                header, stmt = split_prompt(p["prompt"])
                r = Rollout(j["problem_id"], stmt, p["prompt"], full, header=header)
                code, off = build_code(r, cut_proof(full))
                rows.append({"problem_id": j["problem_id"], "trial": j["trial"], "parent_k": j["parent_k"],
                             "k": 1000 * (j["slot"] + 1) + i, "completion": full, "code": code,
                             "proof_offset": off, "n_tokens": n_tok, "truncated": trunc})
        write(fork_path, rows)
    forks = read(fork_path)
    fver = verify_into(verifier, f"{a.eval_dir}/verify_{a.name}.jsonl",
                       [(f["code"], f["proof_offset"]) for f in forks], TIMEOUT, keep_messages=False)
    by_tp: dict = {}
    for f in forks:
        by_tp.setdefault((f["trial"], f["problem_id"]), []).append(f)

    stats = {"problems": len(pids), "trials": n_trials, "budget": a.budget}
    fork_hit, plain_hit = np.zeros((n_trials, len(pids))), np.zeros((n_trials, len(pids)))
    tok_fork = tok_fresh = n_forked = rescued_fork = rescued_fresh = 0
    for t in range(n_trials):
        rows = []
        for i, p in enumerate(pids):
            first, second = tr[p][t]
            fs = by_tp.get((t, p), [])
            rest = fs if fs else second
            rows += [{"problem_id": p, "k": s["k"], "code": s["code"], "proof_offset": s["proof_offset"]}
                     for s in first + rest]
            first_ok = any(ok(ver, s) for s in first)
            fork_hit[t, i] = first_ok or any(ok(ver, s) or ok(fver, s) for s in rest)
            plain_hit[t, i] = first_ok or any(ok(ver, s) for s in second)
            if fs:
                n_forked += 1
                tok_fork += sum(f["n_tokens"] for f in fs)
                tok_fresh += sum(s.get("n_tokens", 0) for s in second)
                rescued_fork += any(ok(fver, f) for f in fs)
                rescued_fresh += any(ok(ver, s) for s in second)
        write(f"{a.eval_dir}/{a.name}_t{t}_{ds}.jsonl.gz", rows)
    n_all = DATASETS.get(ds, len(pids)) if not a.limit else len(pids)
    d = (fork_hit - plain_hit).mean(axis=0)
    rng = np.random.default_rng(0)
    boots = [np.concatenate([d, np.zeros(n_all - len(pids))])[rng.integers(0, n_all, n_all)].mean() for _ in range(5000)]
    stats.update({
        f"pass@{a.budget}_fork_matched": round(100 * fork_hit.mean(axis=0).sum() / n_all, 2),
        f"pass@{a.budget}_plain_same_trials": round(100 * plain_hit.mean(axis=0).sum() / n_all, 2),
        "diff_pp": round(100 * d.sum() / n_all, 2),
        "diff_ci95_pp": [round(100 * float(np.percentile(boots, q)), 2) for q in (2.5, 97.5)],
        "unsolved_after_half": len(unsolved), "with_certified_parent": n_forked,
        "rescued_by_forks": rescued_fork, "rescued_by_fresh_on_same": rescued_fresh,
        "fork_tokens_per_fresh_token": round(tok_fork / max(1, tok_fresh), 3),
    })
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default=os.environ.get("EVAL_DIR", "/data/outputs/eval"))
    ap.add_argument("--data_dir", default="/data/datasets/ds")
    ap.add_argument("--source", default="base", help="model whose eval samples are forked")
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", help="LoRA adapter for the fork continuations (same model as --source)")
    ap.add_argument("--model", default="/data/models/STP_model_Lean_0320")
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--max_parents", type=int, default=4)
    ap.add_argument("--max_certify", type=int, default=6)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=0, help="first N problems per dataset (tests)")
    ap.add_argument("--fake_gen", action="store_true", help="replay the parent's own suffix instead of vLLM (tests)")
    a = ap.parse_args()
    from common.verifier import make_verifier
    work = f"{a.eval_dir}/work_{a.name}"
    os.makedirs(work, exist_ok=True)
    ver = verdicts(a.eval_dir)
    verifier = make_verifier()
    summary = {ds: run_dataset(a, ds, ver, verifier, work) for ds in a.datasets}
    verifier.close()
    json.dump(summary, open(f"{a.eval_dir}/{a.name}_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    open(f"{a.eval_dir}/{a.name}.EVAL_DONE", "w").close()


if __name__ == "__main__":
    main()
