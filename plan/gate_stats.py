"""Per-sample and aggregate statistics for the gate diagnostic: how many failed proofs make a plan
claim, and how often the plan is refuted, insufficient or padded."""
from __future__ import annotations

from collections import defaultdict

from plan.attribution import linear_status
from plan.credit import RolloutReport
from plan.refute import statement_for_refutation

GATE_CLAIM_SHARE = 0.20
GATE_REFUTED_SHARE = 0.10


def var_type(theorem: str) -> str:
    if "ℝ" in theorem or "Real" in theorem or "ℂ" in theorem:
        return "real"
    if "ℕ" in theorem or "ℤ" in theorem or "Nat" in theorem or "Int" in theorem:
        return "int"
    return "other"


def mislabels(rep: RolloutReport) -> tuple[int, int]:
    """(units PVRL's linear rule marks erroneous although block-local status is ok, all units)."""
    an = rep.analysis
    lin = linear_status(an.tree, an.full_events)
    units = [i for i in lin]
    bad = sum(lin[i] == "err" and an.full_status.get(i) == "ok" for i in units)
    return bad, len(units)


def sample_row(problem_id: str, theorem: str, rep: RolloutReport) -> dict:
    an, v = rep.analysis, rep.verdict
    row = {"problem_id": problem_id, "passed": an.passed, "abstain": an.abstain,
           "n_claims": len(an.tree.claims()), "type": var_type(theorem),
           "full_timed_out": an.full_timed_out}
    if an.passed:
        return row
    bad, units = mislabels(rep)
    row.update(mislabeled=bad, units=units,
               unproved=[i for i, f in an.facts.items() if not f.proved],
               syntactic_unused=[i for i, f in an.facts.items() if f.usage == "unused"])
    if v is None:
        return row
    row.update(valid=v.valid, sufficient=v.sufficient, refuted={str(k): x for k, x in v.refuted.items()},
               tested=sorted(v.tested), unreached=sorted(v.unreached), vacuous=sorted(v.vacuous_context),
               unnecessary=sorted(i for i, ok in v.necessary.items() if not ok),
               lean_calls=v.lean_calls, lean_seconds=v.lean_seconds, timeouts=v.timeouts,
               refuted_statements=[{"item": i, "by": x, "stmt": statement_for_refutation(an.tree.items[i])}
                                   for i, x in v.refuted.items()])
    if v.refuted:
        row.update(theorem=theorem, proof=an.proof)
    return row


def _share(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def summarize(rows: list[dict]) -> dict:
    failed = [r for r in rows if not r["passed"]]
    with_claim = [r for r in failed if r["n_claims"] > 0 and not r["abstain"]]
    judged = [r for r in with_claim if r.get("valid")]
    tested = sum(len(r.get("tested", [])) for r in judged)
    by_refuter, by_type_hit, by_type_tested = defaultdict(int), defaultdict(int), defaultdict(int)
    for r in judged:
        by_type_tested[r["type"]] += len(r.get("tested", []))
        for x in r.get("refuted", {}).values():
            by_type_hit[r["type"]] += 1
            for part in x.split("+"):
                by_refuter[part] += 1
    refuted = [r for r in judged if r.get("refuted")]
    problems = defaultdict(list)
    for r in judged:
        problems[r["problem_id"]].append(bool(r.get("refuted")))
    out = {
        "samples": len(rows), "failed": len(failed),
        "abstain_share_of_failed": _share(sum(bool(r["abstain"]) for r in failed), len(failed)),
        "failed_with_claim_share": _share(sum(r["n_claims"] > 0 for r in failed), len(failed)),
        "claim_bearing_failures": len(with_claim), "judged": len(judged),
        "refuted_share": _share(len(refuted), len(judged)),
        "insufficient_share": _share(sum(r.get("sufficient") is False for r in judged), len(judged)),
        "unnecessary_share": _share(sum(bool(r.get("unnecessary")) for r in judged), len(judged)),
        "refuted_or_insufficient_share": _share(
            sum(bool(r.get("refuted")) or r.get("sufficient") is False for r in judged), len(judged)),
        "refuter_hit_rate": _share(sum(len(r.get("refuted", {})) for r in judged), tested),
        "refuted_claims_by_refuter": dict(by_refuter),
        "hit_rate_by_type": {t: _share(by_type_hit[t], n) for t, n in by_type_tested.items()},
        "vacuous_context_claims": sum(len(r.get("vacuous", [])) for r in judged),
        "unreached_claims": sum(len(r.get("unreached", [])) for r in judged),
        "problems_with_a_refuted_failure": sum(any(v) for v in problems.values()),
        "problems_judged": len(problems),
        "pvrl_mislabel_rate": _share(sum(r.get("mislabeled", 0) for r in failed),
                                     sum(r.get("units", 0) for r in failed)),
        "extra_lean_calls_per_judged": _share(sum(r.get("lean_calls", 0) for r in judged), len(judged)),
        "extra_lean_seconds_per_judged": _share(int(sum(r.get("lean_seconds", 0.0) for r in judged)), len(judged)),
        "extra_call_timeouts": sum(r.get("timeouts", 0) for r in judged),
    }
    share, ref = out["failed_with_claim_share"], out["refuted_share"]
    out["gate_pass"] = bool(share is not None and ref is not None and share >= GATE_CLAIM_SHARE
                            and ref >= GATE_REFUTED_SHARE)
    return out
