"""Builds VerifyResults by hand, placing tactics and messages at substrings of the code, so credit
logic can be tested without Lean. Positions follow the verifier's conventions."""
from __future__ import annotations

import re

from common.code import build_code, cut_proof
from common.types import Rollout, VerifyResult

HEADER = "import Mathlib\nimport Aesop\nset_option maxHeartbeats 0\nopen BigOperators Real Nat Topology Rat\n\n"


def find(code: str, needle: str, nth: int = 0, after: int = 0) -> int:
    return [m.start() for m in re.finditer(re.escape(needle), code) if m.start() >= after][nth]


def pos(code: str, idx: int) -> tuple[int, int]:
    return code.count("\n", 0, idx) + 1, idx - (code.rfind("\n", 0, idx) + 1)


def msg(code: str, needle: str, text: str = "linarith failed", severity: str = "error", nth: int = 0, after: int = 0):
    i = find(code, needle, nth, after)
    line, col = pos(code, i)
    eline, ecol = pos(code, i + len(needle))
    return {"severity": severity, "line": line, "col": col, "end_line": eline, "end_col": ecol, "text": text}


def tac(code: str, needle: str, nth: int = 0, span: str | None = None, after: int = 0) -> dict:
    s = find(code, needle, nth, after)
    return {"start": s, "end": s + len(span if span is not None else needle), "text": needle}


def char_tokens(text: str, width: int = 2):
    offs = [(k, min(k + width, len(text))) for k in range(0, len(text), width)]
    return list(range(len(offs))), offs


def rollout(statement: str, completion: str, passed=False, header: str = HEADER, timed_out=False):
    ids, offs = char_tokens(completion)
    r = Rollout("p", statement, "", completion, ids, offs, header=header)
    r.code, r.proof_offset = build_code(r, cut_proof(completion))
    r.verify = VerifyResult(passed, [], [], timed_out, 1.0, passed)
    return r
