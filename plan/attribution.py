"""Assigns Lean error positions to items of the plan tree and applies the first-error rule
inside each tactic block (block-local) or over the whole proof (PVRL's linear rule)."""
from __future__ import annotations

from dataclasses import dataclass, field

from plan.tree import RECOVERING_KINDS, Block, PlanTree

UNSOLVED = "unsolved goals"


@dataclass
class Events:
    own: dict[int, list[int]] = field(default_factory=dict)  # item id -> error positions
    unsolved: set[int] = field(default_factory=set)  # block ids that ended with goals open

    def add_own(self, item_id: int, pos: int) -> None:
        self.own.setdefault(item_id, []).append(pos)


def locate(tree: PlanTree, pos: int) -> tuple[str, int]:
    """('item', id) for an error on the item's own tokens, ('block', id) for a block-level one."""
    if pos < 0:
        return "block", tree.root.id
    blk = tree.root
    while True:
        before = [it for it in blk.items if it.start <= pos]
        if not before:
            return "block", blk.id
        it = before[-1]
        inner = None
        for nb in it.blocks:
            if nb.header and nb.header[0] <= pos < nb.header[1]:
                return "block", nb.id
            if nb.items and nb.start <= pos < max(nb.end, nb.start + 1):
                inner = nb
        if inner is None:
            return "item", it.id
        blk = inner


def attribute(tree: PlanTree, errors: list[tuple[int, str]]) -> Events:
    """errors: (proof position, message text) for error-severity messages."""
    ev = Events()
    for pos, text in errors:
        kind, ident = locate(tree, pos)
        if kind == "item" and text.startswith(UNSOLVED) and tree.items[ident].blocks:
            kind, ident = "block", tree.items[ident].blocks[-1].id
        if kind == "item":
            ev.add_own(ident, pos)
        else:
            ev.unsolved.add(ident)
    return ev


def _mark_after(tree: PlanTree, item_id: int, st: dict[int, str]) -> None:
    st[item_id] = "after"
    for d in tree.descendants(item_id):
        st[d.id] = "after"


def _walk(tree: PlanTree, blk: Block, ev: Events, st: dict[int, str]) -> bool:
    """Fills st for the block; returns True if an error escapes the block to its parent."""
    failed = False
    for it in blk.items:
        if failed:
            _mark_after(tree, it.id, st)
            continue
        own = it.id in ev.own
        for nb in it.blocks:
            escaped = _walk(tree, nb, ev, st)
            own = own or (escaped and nb.kind not in RECOVERING_KINDS)
        st[it.id] = "err" if own else "ok"
        if own and blk.kind != "calc":
            failed = True
    return failed or (blk.id in ev.unsolved)


def block_status(tree: PlanTree, ev: Events) -> dict[int, str]:
    """Per item: ok | err | after (skipped: an earlier sibling failed) | open (last item of a
    block that ended with goals left)."""
    st: dict[int, str] = {}
    _walk(tree, tree.root, ev, st)
    for b in ev.unsolved:
        leaf = last_leaf(tree, tree.blocks[b])
        if leaf is not None and st.get(leaf) == "ok":
            st[leaf] = "open"
    return st


def last_leaf(tree: PlanTree, blk: Block) -> int | None:
    """The item that takes the blame when a block ends with goals open."""
    for it in reversed(blk.items):
        if it.container and it.blocks:
            inner = last_leaf(tree, it.blocks[-1])
            if inner is not None:
                return inner
            continue
        return it.id
    return None


def linear_status(tree: PlanTree, ev: Events) -> dict[int, str]:
    """PVRL's rule: items sorted by position, everything from the first error on is erroneous."""
    items = sorted((it for it in tree.items.values() if not it.container), key=lambda x: x.start)
    bad = set(ev.own)
    for b in ev.unsolved:
        leaf = last_leaf(tree, tree.blocks[b])
        if leaf is not None:
            bad.add(leaf)
    st, hit = {}, False
    for it in items:
        hit = hit or it.id in bad
        st[it.id] = "err" if hit else "ok"
    return st
