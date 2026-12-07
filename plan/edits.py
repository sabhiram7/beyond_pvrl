"""Applies non-overlapping text edits and keeps a map from edited positions back to the original
text, so Lean messages on a skeleton or refutation file can be traced to the item they concern."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    new: str
    tag: str | None = None


@dataclass(frozen=True)
class Segment:
    new_start: int
    new_end: int
    orig_start: int
    orig_end: int
    tag: str | None  # None for copied original text


def apply_edits(text: str, edits: list[Edit]) -> tuple[str, list[Segment]]:
    order = sorted(range(len(edits)), key=lambda k: (edits[k].start, edits[k].end, k))
    out, segs, cur, pos = [], [], 0, 0
    for k in order:
        e = edits[k]
        if e.start < cur:
            raise ValueError(f"overlapping edits at {e.start}")
        if e.start > cur:
            out.append(text[cur:e.start])
            segs.append(Segment(pos, pos + e.start - cur, cur, e.start, None))
            pos += e.start - cur
        out.append(e.new)
        segs.append(Segment(pos, pos + len(e.new), e.start, e.end, e.tag))
        pos += len(e.new)
        cur = e.end
    out.append(text[cur:])
    segs.append(Segment(pos, pos + len(text) - cur, cur, len(text), None))
    return "".join(out), segs


def map_back(segs: list[Segment], pos: int) -> tuple[int, str | None]:
    """Original position of an edited position, and the tag if it falls inside an edit."""
    if pos < 0:
        return pos, None
    for s in segs:
        if s.new_start <= pos < s.new_end:
            if s.tag is None:
                return s.orig_start + (pos - s.new_start), None
            return s.orig_start, s.tag
    last = segs[-1]
    return last.orig_end, None
