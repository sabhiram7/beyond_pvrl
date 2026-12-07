"""Finds the failing spots of a proof from Lean's error messages and tactic spans. A spot is a
region of the full code (start, end) that a closer, or `sorry`, replaces. Errors on a tactic
replace that tactic and the rest of its block (Lean never ran the rest); `unsolved goals`
errors become an insertion at the end of the block."""
from __future__ import annotations

import re
from dataclasses import dataclass

from common.code import line_starts, offset_of


@dataclass(frozen=True)
class Spot:
    start: int
    end: int
    kind: str  # tactic | value | unsolved
    indent: int  # column for an inserted line (unsolved only)
    error: str


def error_ranges(messages: list[dict], code: str) -> list[tuple[int, int, str]]:
    starts = line_starts(code)
    out = []
    for m in messages:
        if m["severity"] != "error" or m.get("line") is None:
            continue
        s = offset_of(starts, m["line"], m["col"])
        e = offset_of(starts, m["end_line"], m["end_col"]) if m.get("end_line") else s
        out.append((s, max(s, e), m["text"]))
    return out


def innermost(tactics: list[dict], s: int, e: int) -> dict | None:
    for lo, hi in ((s, e), (s, s)):
        hits = [t for t in tactics if t["start"] <= lo and t["end"] >= hi and t["end"] > t["start"]]
        if hits:
            return min(hits, key=lambda t: t["end"] - t["start"])
    return None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def block_end(code: str, span_start: int, span_end: int) -> int:
    """End of the tactic block that the span opens or continues: following lines indented at least
    as far as the span's column, up to the first line indented less."""
    col = span_start - (code.rfind("\n", 0, span_start) + 1)
    line_end = code.find("\n", span_end)
    tail = code[span_end: line_end if line_end >= 0 else len(code)]
    end = span_end
    if tail.lstrip().startswith(";"):
        end = span_end + len(tail.rstrip())
    pos = line_end
    while pos >= 0:
        nxt = code.find("\n", pos + 1)
        line = code[pos + 1: nxt if nxt >= 0 else len(code)]
        if line.strip() and not line.lstrip().startswith("--"):
            if _indent(line) < col:
                break
            end = pos + 1 + len(line.rstrip())
        pos = nxt
    return end


def _top_level_assign(text: str) -> int | None:
    depth = 0
    for i, ch in enumerate(text):
        depth += ch in "([{⟨"
        depth -= ch in ")]}⟩"
        if depth == 0 and text.startswith(":=", i):
            return i
    return None


def _value_spot(code: str, tac: dict, s: int, text: str) -> Spot | None:
    if not re.match(r"(have|replace)\b", tac["text"].lstrip()):
        return None
    k = _top_level_assign(tac["text"])
    if k is None or s <= tac["start"] + k + 1:
        return None
    return Spot(tac["start"] + k + 2, tac["end"], "value", 0, text)


def _unsolved_spot(code: str, tactics: list[dict], s: int, e: int, text: str) -> Spot:
    """Lean reports the error on the whole `by` block, or only on the `·` token of a bullet; in
    the second case the block is the run of tactics after the bullet."""
    inside = [t for t in tactics if s <= t["start"] < e]
    after = [t for t in tactics if t["start"] >= e]
    if inside:
        end, anchor = e, min(t["start"] for t in inside)
    elif code[s:e].strip() in ("·", ".") and after:
        nxt = min(after, key=lambda t: t["start"])
        end, anchor = block_end(code, nxt["start"], nxt["end"]), nxt["start"]
    else:
        end, anchor = e, s
    return Spot(end, end, "unsolved", anchor - (code.rfind("\n", 0, anchor) + 1), text)


def spot_for(code: str, tactics: list[dict], rng: tuple[int, int, str]) -> Spot | None:
    s, e, text = rng
    if text.startswith("unsolved goals"):
        return _unsolved_spot(code, tactics, s, e, text)
    tac = innermost(tactics, s, e)
    if tac is None:
        return None
    return _value_spot(code, tac, s, text) or Spot(tac["start"], block_end(code, tac["start"], tac["end"]),
                                                    "tactic", 0, text)


def merge(spots: list[Spot]) -> list[Spot]:
    out: list[Spot] = []
    for sp in sorted(spots, key=lambda x: (x.start, -x.end)):
        if out and sp.start < out[-1].end:
            continue
        if out and sp == out[-1]:
            continue
        out.append(sp)
    return out


def failing_spots(code: str, proof_offset: int, messages: list[dict], tactics: list[dict]) -> tuple[list[Spot], int]:
    """(spots in the proof region, number of errors that could not be localised)."""
    spots, lost = [], 0
    for rng in error_ranges(messages, code):
        sp = spot_for(code, tactics, rng) if rng[0] >= proof_offset else None
        if sp is None or sp.start < proof_offset:
            lost += 1
        else:
            spots.append(sp)
    return merge(spots), lost
