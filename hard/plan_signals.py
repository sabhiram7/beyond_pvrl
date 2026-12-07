"""Purely textual features of a proof that may measure plan quality: the claims it states, whether a claim
restates the goal, how much new content a claim brings relative to the theorem, and the opening strategy."""
from __future__ import annotations

import re

from common.data import signature
from hard.leakage import split_binders, tokens

HAVE = re.compile(r"^[ \t]*(?:have|obtain|suffices)\b([^\n]*(?:\n[ \t]+[^\n]*?)??):=", re.M)
HEAD = re.compile(r"^[ \t]*(?:·\s*)?([a-zA-Z_][\w?!']*)", re.M)
STRUCTURAL = {"have", "obtain", "suffices", "intro", "intros", "norm_num", "simp", "simp_all", "field_simp", "ring_nf",
              "ring", "rw", "norm_cast", "push_cast", "linarith", "nlinarith", "omega", "positivity", "aesop", "constructor",
              "refine", "apply", "exact", "use", "cases", "rcases", "induction", "by_contra", "by_cases", "interval_cases",
              "contrapose", "calc", "decide", "rintro", "cases'", "induction'", "unfold", "subst", "nth_rw", "conv", "let", "set"}


def theorem_parts(statement: str) -> tuple[list[str], str]:
    groups, goal = split_binders(signature(statement))
    return groups, goal


def claim_of(header: str) -> str | None:
    """Statement of a `have` header such as ` h : a = b `, or None when it states nothing explicit."""
    depth = 0
    for i, c in enumerate(header):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ":" and depth == 0 and header[i + 1:i + 2] != "=":
            return header[i + 1:].strip()
    return None


def claims(proof: str) -> list[tuple[int, str]]:
    """(char offset, statement) of every explicit claim, in order."""
    out = []
    for m in HAVE.finditer(proof):
        c = claim_of(m.group(1))
        if c:
            out.append((m.start(), c))
    return out


def norm(text: str) -> str:
    return " ".join(tokens(text))


def overlap(a: str, b: str) -> float:
    x, y = set(tokens(a)), set(tokens(b))
    return len(x & y) / max(1, len(x | y))


def restates_goal(claim: str, goal: str, thresh: float = 0.8) -> bool:
    n, g = norm(claim), norm(goal)
    return n == g or overlap(claim, goal) >= thresh


def novelty(claim: str, statement: str) -> float:
    """Share of the claim's tokens absent from the theorem statement: new terms, numbers or functions."""
    c = tokens(claim)
    seen = set(tokens(signature(statement)))
    return sum(t not in seen for t in c) / max(1, len(c))


def complexity_ratio(claim: str, goal: str) -> float:
    return len(tokens(claim)) / max(1, len(tokens(goal)))


def heads(proof: str) -> list[str]:
    """Tactic heads at line starts, `have` excluded: it opens most lines and says nothing about the shape."""
    return [h for h in HEAD.findall(proof) if h in STRUCTURAL and h != "have"]


def opening(proof: str, k: int = 2) -> str:
    return ">".join(heads(proof)[:k])


def first_error_offset(completion: str, messages: list[dict], prefix_lines: int) -> int | None:
    """Char offset in the completion of the first error, from Lean's 1-based line in the full code."""
    lines = [m["line"] - 1 - prefix_lines for m in messages if m.get("severity") == "error"]
    lines = [x for x in lines if x >= 0]
    if not lines:
        return None
    parts = completion.split("\n")
    return sum(len(p) + 1 for p in parts[:min(lines)])
