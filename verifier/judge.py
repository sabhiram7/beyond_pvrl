"""Turns Lean's messages for one proof attempt into a pass/fail verdict with a reason."""
from .axioms import axioms_at_line, nonstandard


def has_sorry(messages, sorries):
    if sorries:
        return True
    return any("sorry" in m["data"] for m in messages if m["severity"] == "warning")


def judge(messages, sorries, print_line, allowed):
    errors = [m["data"] for m in messages if m["severity"] == "error"]
    if errors:
        return {"ok": False, "reason": "error", "detail": errors[0][:300], "axioms": None}
    found = axioms_at_line(messages, print_line)
    if found is None:
        return {"ok": False, "reason": "no_axiom_report", "detail": "", "axioms": None}
    axioms = sorted(found)
    if has_sorry(messages, sorries) or "sorryAx" in found:
        return {"ok": False, "reason": "sorry", "detail": "", "axioms": axioms}
    bad = nonstandard(found, allowed)
    if bad:
        return {"ok": False, "reason": "bad_axiom", "detail": ", ".join(bad), "axioms": axioms}
    return {"ok": True, "reason": "ok", "detail": "", "axioms": axioms}
