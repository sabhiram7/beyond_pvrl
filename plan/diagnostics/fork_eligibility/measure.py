"""Counts how many base-model failures are "sound plan, failed leaf": the sorry-skeleton closes the
goal and the only errors sit inside claim bodies. For those, measures where the first failed claim
sits in the proof (how much text a continuation would have to regenerate), what closed it, and what
Lean said. Pure Python over the gate outputs; no Lean calls.

    python -m plan.diagnostics.fork_eligibility.measure --verified gate/out/verified.jsonl \\
        --rows gate/out2/rows.jsonl --out gate/fork/summary.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

from plan.analysis import analyse, error_positions, full_code
from plan.config import PlanCreditConfig
from plan.gate import to_rollout

CLOSERS = ("nlinarith", "linarith", "positivity", "norm_num", "omega", "simp", "field_simp", "ring",
           "nlinarith!", "decide", "exact", "apply", "rw", "aesop", "constructor", "intro", "cases", "rcases")


def head_of(body: str) -> str:
    text = body.strip()
    if text.startswith("by"):
        text = text[2:].strip()
    m = re.match(r"[A-Za-z_][A-Za-z0-9_!?']*", text)
    return m.group(0) if m else text[:12]


def body_shape(body: str) -> str:
    lines = [ln for ln in body.strip().splitlines() if ln.strip() and ln.strip() != "by"]
    if len(lines) <= 1:
        return "one_tactic"
    return "multi_tactic"


def error_class(text: str) -> str:
    t = text.lower()
    if "linarith failed" in t:
        return "linarith_failed"
    if "unsolved goals" in t:
        return "unsolved_goals"
    if "unknown" in t and ("identifier" in t or "constant" in t):
        return "unknown_identifier"
    if "type mismatch" in t or "application type mismatch" in t:
        return "type_mismatch"
    if "timeout" in t or "heartbeat" in t:
        return "timeout"
    if "failed to prove positivity" in t or "positivity" in t:
        return "positivity_failed"
    if "omega" in t:
        return "omega_failed"
    if "simp made no progress" in t or "simp" in t:
        return "simp"
    if "ring" in t:
        return "ring_failed"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verified", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    samples = [json.loads(l) for l in open(args.verified)]
    rows = [json.loads(l) for l in open(args.rows)]
    assert len(samples) == len(rows)
    cfg = PlanCreditConfig()

    by_problem = defaultdict(list)
    for r in rows:
        by_problem[r["problem_id"]].append(r)
    all_fail = {p for p, rs in by_problem.items() if not any(r["passed"] for r in rs)}

    failed = [k for k, r in enumerate(rows) if not r["passed"]]
    eligible, details = [], []
    heads, shapes, errs, n_unproved = Counter(), Counter(), Counter(), Counter()
    prefix_fracs, suffix_chars, body_chars, proof_chars = [], [], [], []
    for k in failed:
        r, s = rows[k], samples[k]
        assert r["problem_id"] == s["problem_id"]
        if not r.get("valid") or not r.get("sufficient") or not r.get("unproved"):
            continue
        ro = to_rollout(s)
        an = analyse(ro, cfg)
        items = [an.tree.items[i] for i in r["unproved"] if i in an.tree.items]
        items = [it for it in items if it.claim and it.claim.value is not None]
        if not items:
            continue
        first = min(items, key=lambda it: it.start)
        v0, v1 = first.claim.value
        proof = an.proof
        body = proof[v0:v1]
        code, off = full_code(ro, proof, cfg)
        in_body = [t for p, t in error_positions(s["verify"]["messages"], code, off) if v0 <= p < v1]
        ecls = error_class(in_body[0]) if in_body else "no_error_in_span"
        eligible.append(k)
        n_unproved[len(items)] += 1
        heads[head_of(body)] += 1
        shapes[body_shape(body)] += 1
        errs[ecls] += 1
        prefix_fracs.append(v0 / max(1, len(proof)))
        suffix_chars.append(len(proof) - v0)
        body_chars.append(v1 - v0)
        proof_chars.append(len(proof))
        details.append({"idx": k, "problem_id": r["problem_id"], "all_fail_group": r["problem_id"] in all_fail,
                        "n_unproved": len(items), "prefix_chars": v0, "body_chars": v1 - v0,
                        "suffix_chars": len(proof) - v0, "proof_chars": len(proof), "head": head_of(body),
                        "shape": body_shape(body), "error": ecls, "stmt": first.claim.stmt_text[:160]})

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None

    n_el = len(eligible)
    el_all_fail = sum(d["all_fail_group"] for d in details)
    problems_all_fail = len(all_fail)
    all_fail_with_eligible = len({d["problem_id"] for d in details if d["all_fail_group"]})
    mean_chars = sum(len(s["completion"]) for s in samples) / len(samples)
    summary = {
        "samples": len(samples), "failed": len(failed), "eligible": n_el,
        "eligible_share_of_failed": round(n_el / len(failed), 4),
        "one_claim_away": n_unproved[1], "one_away_share_of_failed": round(n_unproved[1] / len(failed), 4),
        "unproved_count_dist": dict(sorted(n_unproved.items())),
        "all_fail_problems": problems_all_fail, "all_fail_problems_with_eligible": all_fail_with_eligible,
        "eligible_in_all_fail_groups": el_all_fail,
        "first_failed_body_head": heads.most_common(12), "first_failed_body_shape": dict(shapes),
        "first_failed_body_error": errs.most_common(12),
        "prefix_frac_q25_50_75": [round(q(prefix_fracs, p), 3) for p in (0.25, 0.5, 0.75)],
        "suffix_chars_q25_50_75": [q(suffix_chars, p) for p in (0.25, 0.5, 0.75)],
        "body_chars_q25_50_75": [q(body_chars, p) for p in (0.25, 0.5, 0.75)],
        "proof_chars_q25_50_75": [q(proof_chars, p) for p in (0.25, 0.5, 0.75)],
        "mean_completion_chars_all_samples": round(mean_chars, 1),
    }
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "details": details}, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
