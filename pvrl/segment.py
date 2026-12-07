"""Splits a proof into the tactic list PVRL scores and finds where Lean's errors fall.

Tactics come from Lean's InfoTree (the REPL's allTactics). When a tactic throws, Lean skips the rest
of its block, so those tactics never reach the InfoTree; a line-based segmenter recovers them, but only
after the first error, where they all get the same score anyway. All offsets are codepoints relative
to the proof text (the completion before the code fence).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from common.code import banned_hits, line_starts, offset_of, strip_comments


@dataclass(frozen=True)
class Tactic:
    start: int
    end: int
    source: str


_CONT_END = re.compile(r"(,|\(|\[|\{|:=|<;>|\bby|=>|←|[+\-*/^=<>≤≥≠∧∨→↔∣|]|\bat|\bwith|\bfrom|\busing|"
                       r"\bexact|\brefine|\bapply|\bshow|\bcalc|\bfun|\bhave|\bsuffices)\s*$")
_LEAD = re.compile(r"^(\s*(?:·|\.(?=\s)|<;>|(?:case|next)\b[^\n]*?=>)\s*)+")


def _continues(prev: str) -> bool:
    if re.search(r"\bat\s+(\*|[^\n]*⊢)$", prev):
        return False
    return bool(_CONT_END.search(prev))


def lean_tactics(vr, proof_offset: int, proof_len: int) -> list[Tactic]:
    """InfoTree tactics inside the proof, deduplicated by start (the longest span wins)."""
    by_start: dict[int, Tactic] = {}
    for t in vr.tactics:
        s, e = int(t["start"]) - proof_offset, int(t["end"]) - proof_offset
        if 0 <= s < proof_len:
            e = max(s + 1, min(e, proof_len))
            if s not in by_start or e > by_start[s].end:
                by_start[s] = Tactic(s, e, "lean")
    return sorted(by_start.values(), key=lambda t: t.start)


def error_starts(vr, code: str, proof_offset: int, proof: str) -> list[int]:
    """Proof-relative start of every error message, plus banned constructs as pseudo-errors."""
    starts = line_starts(code)
    out = [offset_of(starts, m["line"], m["col"]) - proof_offset
           for m in vr.messages if m.get("severity") == "error" and m.get("line") is not None]
    out += [pos for _, pos in banned_hits(proof)]
    return sorted(out)


def text_tactics(proof: str, after: int, taken_lines: set[int]) -> list[Tactic]:
    """Tactic starts by layout for the line containing `after` and every later line, skipping lines
    that hold an InfoTree tactic start and continuation lines."""
    clean = strip_comments(proof)
    out, depth, pos, prev = [], 0, 0, ""
    for line in [x + "\n" for x in clean.split("\n")[:-1]] + [clean.split("\n")[-1]]:
        line_start, pos = pos, pos + len(line)
        stripped = line.strip()
        depth_at_start = depth
        depth = max(0, depth + sum(line.count(c) for c in "([{⟨") - sum(line.count(c) for c in ")]}⟩"))
        if not stripped:
            continue
        cont = depth_at_start > 0 or _continues(prev) or stripped.startswith(("_", "|"))
        prev = stripped
        if pos <= after or cont or line_start in taken_lines:
            continue
        body = line.rstrip("\n")
        lead = _LEAD.match(body)
        first = lead.end() if lead else len(body) - len(body.lstrip())
        if first >= len(body) or body[first:].strip() == "by":
            continue
        out.append(Tactic(line_start + first, line_start + len(body), "text"))
        for m in re.finditer(r"<;>\s*", body[first:]):
            s = line_start + first + m.end()
            if s < line_start + len(body):
                out.append(Tactic(s, line_start + len(body), "text"))
    return out


def lines_with_starts(proof: str, tactics: list[Tactic]) -> set[int]:
    starts = line_starts(proof)
    out = set()
    for t in tactics:
        k = max(i for i, s in enumerate(starts) if s <= t.start)
        out.add(starts[k])
    return out


def contains(t: Tactic, e: int) -> bool:
    return t.start <= e < t.end


def first_error_index(tactics: list[Tactic], errs: list[int], attrib: str, proof_len: int) -> int | None:
    """Index of the earliest tactic that contains an error; None if no error falls in any tactic."""
    for k, t in enumerate(tactics):
        if attrib == "partition":
            end = tactics[k + 1].start if k + 1 < len(tactics) else proof_len
            hit = any(t.start <= e < end for e in errs)
        else:
            hit = any(contains(t, e) for e in errs)
        if hit:
            return k
    return None
