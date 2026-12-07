"""Test helpers: build rollouts from a theorem and proof, place fake Lean messages by searching
for a substring in the code, and a scripted verifier that stands in for Lean."""
from __future__ import annotations

import re

from plan.config import PlanCreditConfig
from plan.ptypes import Rollout, VerifyResult

THM = "theorem t (x : ℝ) (h₀ : 0 < x) (h₁ : x ^ 2 = 4) : x = 2 := by"


def code_of(theorem: str, completion: str, cfg: PlanCreditConfig | None = None) -> str:
    return (cfg or PlanCreditConfig()).header + theorem + completion.split("```")[0]


def msg_at(code: str, needle: str, text: str = "linarith failed", severity: str = "error", nth: int = 0) -> dict:
    idx = [m.start() for m in re.finditer(re.escape(needle), code)][nth]
    line = code.count("\n", 0, idx) + 1
    col = idx - (code.rfind("\n", 0, idx) + 1)
    return {"severity": severity, "line": line, "col": col, "end_line": line, "end_col": col + len(needle), "text": text}


def char_tokens(completion: str, width: int = 3) -> tuple[list[int], list[tuple[int, int]]]:
    offs = [(k, min(k + width, len(completion))) for k in range(0, len(completion), width)]
    return list(range(len(offs))), offs


def rollout(completion: str, messages=(), passed=False, theorem=THM, timed_out=False, cfg=None) -> Rollout:
    ids, offs = char_tokens(completion)
    vr = VerifyResult(passed, list(messages), [], timed_out, 1.0)
    return Rollout("p", theorem, "", completion, ids, offs, vr)


def markers(code: str) -> list[dict]:
    out = []
    for m in re.finditer(r'trace "(plan_mark_\w+)"', code):
        out.append(msg_at(code, m.group(0), m.group(1), "info"))
    return out


class ScriptedVerifier:
    """respond(code) -> list of messages, or a VerifyResult to return as is."""

    def __init__(self, respond):
        self.respond, self.calls = respond, []

    def verify_many(self, codes, timeout):
        out = []
        for c in codes:
            self.calls.append((c, timeout))
            r = self.respond(c)
            out.append(r if isinstance(r, VerifyResult) else VerifyResult(False, r, [], False, 0.5))
        return out
