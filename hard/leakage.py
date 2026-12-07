"""Finds training candidates that repeat an eval statement. Beyond common.data's name and signature keys it
also compares statements with variable names, hypothesis order, numerals' spacing and casts normalised,
compares goals alone, and flags high token-shingle overlap. False positives only cost a training prompt."""
from __future__ import annotations

import collections
import re
import unicodedata

from common.data import signature

KEYWORDS = {"Real", "Nat", "Int", "Finset", "sqrt", "log", "exp", "sin", "cos", "tan", "pi", "range", "Icc", "Ico",
            "sum", "prod", "abs", "max", "min", "gcd", "lcm", "choose", "fib", "floor", "ceil", "Prime", "card",
            "ℝ", "ℕ", "ℤ", "ℚ", "ℂ", "in", "fun", "by", "if", "then", "else"}
TOKEN = re.compile(r"[^\W\d_][\w'.₀-₉]*|\d+(?:\.\d+)?|[^\s\w]")
CAST = re.compile(r"\(\s*\(([^()]*)\)\s*:\s*[ℝℕℤℚℂ]\s*\)|\(([^()]*)\s*:\s*[ℝℕℤℚℂ]\s*\)")


def canon(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    for a, b in (("≥", "≤"), (">", "<"), ("√", "Real.sqrt"), ("Real.", ""), ("Nat.", ""), ("Int.", ""), ("Complex.", ""),
                 ("∑", "sum"), ("∏", "prod"), ("λ", "fun"), ("→", "->"), ("↔", "<->")):
        text = text.replace(a, b)
    return text


def tokens(text: str) -> list[str]:
    return TOKEN.findall(canon(text))


def alpha_tokens(text: str) -> list[str]:
    """Tokens with every non-keyword identifier renamed in order of first appearance."""
    names: dict[str, str] = {}
    out = []
    for t in tokens(text):
        if t[0].isalpha() and t not in KEYWORDS and t.split(".")[-1] not in KEYWORDS:
            t = names.setdefault(t, f"v{len(names)}")
        out.append(t)
    return out


def split_binders(sig: str) -> tuple[list[str], str]:
    """(top-level binder groups, goal) of a signature `(a b : ℝ) (h : ...) : goal`."""
    groups, depth, start, i = [], 0, None, 0
    while i < len(sig):
        c = sig[i]
        if c in "([{⦃":
            if depth == 0:
                start = i
            depth += 1
        elif c in ")]}⦄":
            depth -= 1
            if depth == 0 and start is not None:
                groups.append(sig[start:i + 1])
                start = None
        elif c == ":" and depth == 0 and sig[i + 1:i + 2] != "=":
            return groups, sig[i + 1:].strip()
        i += 1
    return groups, sig


def hyp_body(group: str) -> str:
    inner = group[1:-1]
    return inner.split(":", 1)[1] if ":" in inner else inner


def goal_key(stmt: str) -> str:
    return " ".join(alpha_tokens(split_binders(signature(stmt))[1]))


def bag_key(stmt: str) -> str:
    """The goal plus the sorted hypotheses, each renamed on its own, so hypothesis order and names do not matter."""
    groups, goal = split_binders(signature(stmt))
    hyps = sorted(" ".join(alpha_tokens(hyp_body(g))) for g in groups)
    return " | ".join(hyps) + " ⊢ " + " ".join(alpha_tokens(goal))


def number_key(stmt: str) -> str:
    """Numerals and operators of the whole statement in order, ignoring identifiers: catches renamed rewrites."""
    return " ".join(t for t in alpha_tokens(signature(stmt)) if not t[0].isalpha())


def shingles(stmt: str, k: int = 4) -> set[tuple]:
    t = alpha_tokens(signature(stmt))
    return {tuple(t[i:i + k]) for i in range(max(1, len(t) - k + 1))}


class Index:
    def __init__(self, statements: list[str], jaccard: float = 0.7, min_goal_tokens: int = 8, min_number_tokens: int = 14):
        self.jaccard, self.min_goal, self.min_num = jaccard, min_goal_tokens, min_number_tokens
        self.sig = {signature(s) for s in statements}
        self.bag = {bag_key(s) for s in statements}
        self.goal = {goal_key(s) for s in statements}
        self.num = {number_key(s) for s in statements}
        self.shingle_sets = [shingles(s) for s in statements]
        self.inverted: dict[tuple, list[int]] = collections.defaultdict(list)
        for i, sh in enumerate(self.shingle_sets):
            for x in sh:
                self.inverted[x].append(i)

    def best_overlap(self, stmt: str) -> float:
        sh = shingles(stmt)
        hits = collections.Counter(i for x in sh for i in self.inverted.get(x, ()))
        return max((n / (len(sh) + len(self.shingle_sets[i]) - n) for i, n in hits.most_common(5)), default=0.0)

    def rule(self, stmt: str) -> str | None:
        """The first rule that flags this statement, or None."""
        if signature(stmt) in self.sig:
            return "exact"
        if bag_key(stmt) in self.bag:
            return "normalised"
        g = goal_key(stmt)
        if g in self.goal and len(g.split()) >= self.min_goal:
            return "same_goal"
        n = number_key(stmt)
        if n in self.num and len(n.split()) >= self.min_num:
            return "same_numbers"
        if self.best_overlap(stmt) >= self.jaccard:
            return "shingles"
        return None
