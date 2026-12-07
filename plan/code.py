"""Turns a completion into Lean code and maps Lean message positions back into the proof text.
Positions are codepoint offsets, the same unit Lean uses for columns and Python uses for str."""
from __future__ import annotations

from plan.ptypes import message_field

FENCE = "```"


def proof_text(completion: str) -> str:
    """The part of the completion Lean sees: everything before the closing code fence."""
    k = completion.find(FENCE)
    return completion if k < 0 else completion[:k]


def default_build_code(header: str, theorem: str, proof: str) -> tuple[str, int]:
    prefix = header + theorem
    return prefix + proof, len(prefix)


def column_at(code: str, offset: int) -> int:
    return offset - (code.rfind("\n", 0, offset) + 1)


def line_starts(code: str) -> list[int]:
    starts = [0]
    starts.extend(i + 1 for i, c in enumerate(code) if c == "\n")
    return starts


def code_index(starts: list[int], line: int, col: int) -> int:
    """Lean lines are 1-based, columns 0-based."""
    line = max(1, min(line, len(starts)))
    return starts[line - 1] + col


def message_pos(msg, starts: list[int], offset: int) -> int | None:
    line, col = message_field(msg, "line"), message_field(msg, "col")
    if line is None or col is None:
        return None
    return code_index(starts, int(line), int(col)) - offset


def is_error(msg) -> bool:
    return str(message_field(msg, "severity", "")).lower() == "error"


def is_parse_error(msg) -> bool:
    text = str(message_field(msg, "text", ""))
    return is_error(msg) and (text.startswith("unexpected") or text.startswith("expected"))

