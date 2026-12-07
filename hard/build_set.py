"""Turns screen verdicts into the training set. Keeps prompts the base solves sometimes but rarely, adds known-true
prompts it missed and the hard STP prompts by their pass rate pooled from training rollouts on the 10k prompts,
and drops statements whose hypotheses are contradictory. MiniF2F-valid never enters training; dev_hard.jsonl only
records which of its screened rows fell in the band.

    python -m hard.build_set --verdicts v.jsonl --screen a.jsonl b.jsonl --samples x.gz y.gz --pooled p.jsonl \
        --train10k t.jsonl --ds ds --stp stp --out_dir out
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json

import numpy as np

from common.code import cut_proof, split_prompt
from common.data import load_jsonl, signature
from hard import leakage, sources
from hard.build_candidates import test_statements
from hard.screen_verify import make_job

FALSE_CLOSERS = "first | contradiction | linarith | nlinarith | omega | (norm_num at *; done) | (simp at *; done)"


def tally(verdicts: list[dict]) -> dict:
    out = collections.defaultdict(lambda: {"n": 0, "c": 0, "stmt_err": False, "to": 0, "pass_idx": []})
    for v in verdicts:
        s = out[v["id"]]
        s["n"] += 1
        s["c"] += int(v["passed"])
        s["to"] += int(v["timed_out"])
        s["stmt_err"] |= v["stmt_err"]
        if v["passed"]:
            s["pass_idx"].append(v["k"])
    return out


def tier(s: dict, known_true: bool, min_n: int, max_rate: float) -> str:
    """band: solved sometimes; zero: never solved but true; easy, statement, unknown and thin are dropped."""
    if s["stmt_err"]:
        return "statement"
    if s["c"] == 0:
        return "zero" if known_true and s["n"] >= min_n else "unknown"
    return "band" if s["c"] / s["n"] <= max_rate else "easy"


def false_goal(statement: str) -> str:
    """The theorem with its goal replaced by False, keeping the name and binders."""
    sig = signature(statement)
    groups, goal = leakage.split_binders(sig)
    k = statement.rfind(goal[:40])
    return statement[:k] + "False := by" if k > 0 else ""


def contradictory(rows: list[dict], proofs: dict, verifier, timeout: float) -> set[str]:
    """Ids whose hypotheses prove False, by a passing proof reused verbatim or by a closer."""
    jobs = []
    for r in rows:
        st = false_goal(split_prompt(r["prompt"])[1])
        if not st:
            continue
        h = r["header"]
        jobs.append((r["id"], h + st + "\n  " + FALSE_CLOSERS))
        if r["id"] in proofs:
            jobs.append((r["id"], h + st + cut_proof(proofs[r["id"]])))
    res = verifier.verify_many([c for _, c in jobs], timeout)
    return {i for (i, _), x in zip(jobs, res) if x.passed}


def dedupe(rows: list[dict]) -> list[dict]:
    """First row of each normalised statement; STP's own rows can repeat a statement under another name."""
    seen, out = set(), []
    for r in rows:
        k = leakage.bag_key(split_prompt(r["prompt"])[1])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--screen", nargs="+", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--train10k", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--stp", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_n", type=int, default=8)
    ap.add_argument("--max_rate", type=float, default=0.4)
    ap.add_argument("--stp_lo", type=float, default=0.03)
    ap.add_argument("--stp_hi", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--jaccard", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = {r["id"]: r for f in a.screen for r in load_jsonl(f)}
    st = tally(load_jsonl(a.verdicts))
    samples = {}
    for p in a.samples:
        with gzip.open(p, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    samples[r["id"]] = r["samples"]
                except Exception:
                    pass
    tiers = {i: tier(s, bool(rows[i].get("known_true")), a.min_n, a.max_rate) for i, s in st.items()}
    report = {"screen_tiers": collections.Counter(tiers.values()),
              "tiers_by_source": collections.Counter(f"{rows[i]['source']}/{t}" for i, t in tiers.items())}
    proofs = {i: samples[i][st[i]["pass_idx"][0]] for i, t in tiers.items() if t == "band"}
    from common.verifier import Verifier
    v = Verifier(a.workers)
    keep = [rows[i] for i, t in tiers.items() if t in ("band", "zero")]
    pooled = {r["id"]: r for r in load_jsonl(a.pooled)}
    tests = test_statements(a.ds, a.stp)
    index = leakage.Index(tests, jaccard=a.jaccard)
    late = collections.Counter()
    for r in list(keep):
        rule = index.rule(r["statement"]) or (None if r["statement"].startswith(("theorem", "lemma")) else "not_a_theorem")
        if rule:
            late[rule] += 1
            keep.remove(r)
    report["leakage_removed_at_final_threshold"] = late
    stp, stp_leak = [], collections.Counter()
    for r in load_jsonl(a.train10k):
        p = pooled.get(r["id"])
        if p is None or not a.stp_lo <= p["passes"] / p["n"] <= a.stp_hi:
            continue
        rule = index.rule(split_prompt(r["prompt"])[1])
        if rule:
            stp_leak[rule] += 1
            continue
        stp.append({**r, "source": "stp_pooled", "class": sources.stmt_class(split_prompt(r["prompt"])[1]),
                    "rate": p["passes"] / p["n"], "tier": "band"})
    report["stp_leakage_removed"] = stp_leak
    bad = contradictory(keep + stp, proofs, v, 15.0)
    v.close()
    report["contradictory_hypotheses"] = collections.Counter(r["source"] for r in keep + stp if r["id"] in bad)
    keep = [r for r in keep if r["id"] not in bad]
    stp = [r for r in stp if r["id"] not in bad]
    for r in keep:
        s = st[r["id"]]
        r.update(n=s["n"], c=s["c"], rate=s["c"] / s["n"], timeouts=s["to"], tier=tiers[r["id"]])
    rng = np.random.default_rng(a.seed)
    band = [r for r in keep if r["tier"] == "band"]
    zero = [r for r in keep if r["tier"] == "zero"]
    dev = [r for r in band if r["source"] == "minif2f_valid"]
    train = dedupe([r for r in band if r["source"] != "minif2f_valid"] + zero + stp)
    rng.shuffle(train)
    for name, data in (("train_hard", train), ("dev_hard", dev)):
        with open(f"{a.out_dir}/{name}.jsonl", "w") as f:
            for r in data:
                f.write(json.dumps({k: r.get(k) for k in ("id", "prompt", "header", "source", "class", "tier", "n", "c", "rate")},
                                   ensure_ascii=False) + "\n")
    report["train"] = {"n": len(train), "source": collections.Counter(r["source"] for r in train),
                       "class": collections.Counter(r["class"] for r in train), "tier": collections.Counter(r["tier"] for r in train),
                       "rate_mean": float(np.mean([r["rate"] for r in train]))}
    report["dev"] = {"n": len(dev), "source": collections.Counter(r["source"] for r in dev)}
    json.dump(report, open(f"{a.out_dir}/report.json", "w"), indent=1, default=dict)
    print(json.dumps(report, indent=1, default=dict))


if __name__ == "__main__":
    main()
