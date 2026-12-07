"""Applies replacements to the code: each spot becomes a given tactic text, either the same text
for every spot or one text per spot (e.g. one closer, the rest `sorry`)."""
from __future__ import annotations

from plan.diagnostics.closer_rescue.spots import Spot


def _piece(sp: Spot, tac: str) -> str:
    if sp.kind == "unsolved":
        return "\n" + " " * sp.indent + tac
    if sp.kind == "value":
        return " by " + tac if not tac.startswith("by") else " " + tac
    return tac


def apply(code: str, spots: list[Spot], tacs: list[str]) -> str:
    out, pos = [], 0
    for sp, tac in zip(spots, tacs):
        out.append(code[pos: sp.start])
        out.append(_piece(sp, tac))
        pos = sp.end
    out.append(code[pos:])
    return "".join(out)


def all_with(code: str, spots: list[Spot], tac: str) -> str:
    return apply(code, spots, [tac] * len(spots))


def only_with(code: str, spots: list[Spot], i: int, tac: str) -> str:
    return apply(code, spots, [tac if j == i else "sorry" for j in range(len(spots))])
