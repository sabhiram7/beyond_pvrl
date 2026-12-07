"""Pass/fail from Lean's plain-dict output for one proof. `pass_lax` is STP's criterion (no error, no
sorry, no warning containing 'failed'); `passed` (strict) also requires a clean banlist and a
`#print axioms` report within {propext, Classical.choice, Quot.sound}."""
from __future__ import annotations

import re

from common.code import ALLOWED_AXIOMS
from common.types import VerifyResult

_DEPENDS = re.compile(r"depends on axioms: \[(.*?)\]", re.S)
_NONE = re.compile(r"does not depend on any axioms")


def parse_axioms(texts: list[str]) -> list[str] | None:
    for t in texts:
        m = _DEPENDS.search(t)
        if m:
            return sorted(a.strip() for a in m.group(1).split(",") if a.strip())
        if _NONE.search(t):
            return []
    return None


def lax_ok(messages: list[dict], n_sorries: int) -> tuple[bool, str]:
    if any(m["severity"] == "error" for m in messages):
        return False, "error"
    if n_sorries or any("declaration uses 'sorry'" in m["text"] for m in messages if m["severity"] == "warning"):
        return False, "sorry"
    if any("failed" in m["text"] for m in messages if m["severity"] == "warning"):
        return False, "failed_warning"
    return True, "ok"


def judge(messages: list[dict], n_sorries: int, tactics: list[dict], axiom_texts: list[str] | None,
          banned: list[str], seconds: float) -> VerifyResult:
    lax, reason = lax_ok(messages, n_sorries)
    axioms = parse_axioms(axiom_texts) if axiom_texts is not None else None
    strict = lax
    if lax and banned:
        strict, reason = False, "banned"
    elif lax and axioms is None:
        strict, reason = False, "no_axiom_report"
    elif lax and not set(axioms) <= ALLOWED_AXIOMS:
        strict, reason = False, "bad_axiom"
    return VerifyResult(strict, messages, axioms or [], False, seconds, lax, tactics, False, banned, reason)


def failure(reason: str, seconds: float, timed_out: bool = False, crashed: bool = False) -> VerifyResult:
    return VerifyResult(False, [], [], timed_out, seconds, False, [], crashed, [], reason)
