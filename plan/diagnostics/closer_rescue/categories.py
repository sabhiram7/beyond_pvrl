"""Puts each failed sample into one of the gate's categories, from its gate row:
no_claim (no graded claim, or the parser abstained), plan_gap (skeleton insufficient even with every
claim granted), execution (skeleton sufficient, so the claim proofs failed), unjudged (claims but no
verdict, e.g. the skeleton was not valid)."""
from __future__ import annotations


def category(row: dict) -> str:
    if row.get("abstain") or row.get("n_claims", 0) == 0:
        return "no_claim"
    if not row.get("valid"):
        return "unjudged"
    return "plan_gap" if row.get("sufficient") is False else "execution"
