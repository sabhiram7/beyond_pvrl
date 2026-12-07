"""Splits Lean 4 proof text into tokens with character offsets, line/column and bracket depth.
It only needs to be exact about the things layout depends on: comments, strings, brackets,
`:=`, `;`, `<;>`, `=>`, `|`, bullets and identifiers. Everything else is a one-character symbol."""
from __future__ import annotations

from dataclasses import dataclass

OPEN = {"(": ")", "[": "]", "{": "}", "⟨": "⟩", "⦃": "⦄", "«": "»"}
CLOSE = {v: k for k, v in OPEN.items()}
MULTI = ["<;>", ":=", "=>", "<-", "->", "..", "::", "|>.", "|>", "<|", "≠", "≤", "≥"]
SUBSCRIPTS = set("₀₁₂₃₄₅₆₇₈₉ₐₑₒₓₔₕₖₗₘₙₚₛₜᵢᵣᵤᵥⱼ")
NOT_IDENT_LETTERS = set("λΠΣ")


@dataclass(frozen=True)
class Token:
    kind: str  # ident | num | sym | str | comment | open | close
    text: str
    start: int
    end: int
    line: int  # 0-based line within the text
    col: int  # column in code coordinates (first line shifted by col0)
    depth: int  # bracket depth before this token (opening tokens carry the outer depth)
    line_start: bool  # first non-comment token on its line


def _ident_start(c: str) -> bool:
    return (c.isalpha() and c not in NOT_IDENT_LETTERS) or c == "_" or c in SUBSCRIPTS


def _ident_char(c: str) -> bool:
    return _ident_start(c) or c.isdigit() or c in "'!?"


def _scan_ident(text: str, i: int) -> int:
    n = len(text)
    while True:
        while i < n and _ident_char(text[i]):
            i += 1
        if i + 1 < n and text[i] == "." and (_ident_start(text[i + 1]) or text[i + 1].isdigit()):
            i += 1
            continue
        return i


def _scan_block_comment(text: str, i: int) -> int:
    level, i, n = 1, i + 2, len(text)
    while i < n and level:
        if text.startswith("/-", i):
            level, i = level + 1, i + 2
        elif text.startswith("-/", i):
            level, i = level - 1, i + 2
        else:
            i += 1
    return i


def _scan_string(text: str, i: int) -> int:
    i, n = i + 1, len(text)
    while i < n and text[i] != '"':
        i += 2 if text[i] == "\\" else 1
    return min(i + 1, n)


def tokenize(text: str, col0: int = 0) -> tuple[list[Token], bool]:
    """Returns (tokens, balanced). Comments are kept as tokens but never mark line_start."""
    toks: list[Token] = []
    stack: list[str] = []
    balanced = True
    i, n, line, line_begin = 0, len(text), 0, 0
    seen_on_line = False
    while i < n:
        c = text[i]
        if c == "\n":
            line, line_begin, seen_on_line, i = line + 1, i + 1, False, i + 1
            continue
        if c in " \t\r":
            i += 1
            continue
        start = i
        if text.startswith("--", i):
            j = text.find("\n", i)
            i, kind = (n if j < 0 else j), "comment"
        elif text.startswith("/-", i):
            i, kind = _scan_block_comment(text, i), "comment"
        elif c == '"':
            i, kind = _scan_string(text, i), "str"
        elif c.isdigit():
            j = i
            while j < n and (text[j].isdigit() or (text[j] == "." and j + 1 < n and text[j + 1].isdigit())):
                j += 1
            i, kind = j, "num"
        elif _ident_start(c):
            i, kind = _scan_ident(text, i), "ident"
        elif c in OPEN:
            i, kind = i + 1, "open"
        elif c in CLOSE:
            i, kind = i + 1, "close"
        else:
            m = next((s for s in MULTI if text.startswith(s, i)), None)
            i, kind = i + (len(m) if m else 1), "sym"
        col = start - line_begin + (col0 if line == 0 else 0)
        depth = len(stack)
        if kind == "open":
            stack.append(text[start])
        elif kind == "close":
            if stack and OPEN[stack[-1]] == text[start]:
                stack.pop()
            else:
                balanced = False
            depth = len(stack)
        is_start = kind != "comment" and not seen_on_line
        if kind != "comment":
            seen_on_line = True
        toks.append(Token(kind, text[start:i], start, i, line, col, depth, is_start))
    return toks, balanced and not stack


def code_tokens(toks: list[Token]) -> list[Token]:
    return [t for t in toks if t.kind != "comment"]
