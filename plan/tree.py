"""Data types for the plan tree: blocks (tactic sequences), items (one tactic each) and claims
(the items that state something the rest of the proof relies on)."""
from __future__ import annotations

from dataclasses import dataclass, field

CLAIM_HEADS = ("have", "replace", "obtain", "suffices")
# Nested blocks whose errors Lean recovers from (the enclosing sequence keeps running).
# Checked on the box by plan/tests/lean/test_lean_semantics.py.
RECOVERING_KINDS = ("body", "bullet", "case", "alt", "suffices_by")


@dataclass
class Claim:
    kind: str  # have | replace | obtain | suffices | calc_step | have_novalue
    names: tuple[str, ...]
    uses_rfl: bool
    stmt: tuple[int, int]  # char span of the statement P in the proof text
    stmt_text: str  # P with comments dropped, on one line
    binders: str  # text between the name and the colon, "" if none
    value: tuple[int, int] | None  # span replaced by `sorry` in the skeleton
    value_kind: str  # by | term | bullet | rest | none
    graded: bool = False
    reason: str = ""
    truth_testable: bool = True
    bullet_item: int | None = None  # have_novalue: the bullet item that proves it
    calc_lhs: str | None = None  # calc steps: explicit relation used for refutation


@dataclass
class Block:
    id: int
    kind: str  # root | body | bullet | case | alt | calc | suffices_by
    col: int
    items: list["Item"] = field(default_factory=list)
    start: int = 0
    end: int = 0
    header: tuple[int, int] | None = None  # opener tokens: errors here mean "block left goals open"
    parent_item: int | None = None


@dataclass
class Item:
    id: int
    head: str
    start: int
    end: int
    tok_lo: int
    tok_hi: int
    block: int  # id of the block this item belongs to
    blocks: list[Block] = field(default_factory=list)
    claim: Claim | None = None
    container: bool = False  # bullet / case / next: no tactic of its own


@dataclass
class PlanTree:
    text: str  # the proof text the spans refer to
    root: Block
    blocks: dict[int, Block]
    items: dict[int, Item]
    anomalies: list[str]
    toks: list = field(default_factory=list)

    def claims(self, graded_only: bool = True) -> list[Item]:
        out = [it for it in sorted(self.items.values(), key=lambda x: x.start) if it.claim]
        return [it for it in out if it.claim.graded] if graded_only else out

    def ancestors(self, item_id: int) -> list[Block]:
        chain, blk = [], self.blocks[self.items[item_id].block]
        while True:
            chain.append(blk)
            if blk.parent_item is None:
                return chain
            blk = self.blocks[self.items[blk.parent_item].block]

    def descendants(self, item_id: int) -> list[Item]:
        out = []
        for b in self.items[item_id].blocks:
            for it in b.items:
                out.append(it)
                out.extend(self.descendants(it.id))
        return out
