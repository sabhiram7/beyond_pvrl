"""The closer portfolio and the small helpers that turn closers into Lean tactic text.
Each closer must close the goal completely, so simp and norm_num are followed by `done`."""
from __future__ import annotations

CLOSERS: dict[str, str] = {
    "linarith": "linarith",
    "nlinarith": "nlinarith",
    "positivity": "positivity",
    "norm_num": "(norm_num; done)",
    "omega": "omega",
    "simp": "(simp; done)",
    "ring_nf": "(ring_nf; done)",
    "field_simp": "(field_simp; try ring_nf; done)",
    "decide": "decide",
    "aesop": "(aesop; done)",
}


def portfolio(names: list[str] | None = None) -> str:
    names = names or list(CLOSERS)
    return "first " + " ".join(f"| {CLOSERS[n]}" for n in names)


def single(name: str) -> str:
    return CLOSERS[name]
