"""Builds the sorry-skeleton (every graded claim's proof replaced by `sorry`) and the
leave-one-claim-out variants used by the stricter necessity check."""
from __future__ import annotations

from plan.edits import Edit
from plan.tree import Item, PlanTree


def claim_edits(tree: PlanTree, it: Item) -> list[Edit]:
    c = it.claim
    tag = f"sk{it.id}"
    if c.kind == "have_novalue" and c.bullet_item is not None:
        bullet = tree.items[c.bullet_item]
        return [Edit(c.stmt[1], c.stmt[1], " := sorry", tag), Edit(bullet.start, bullet.end, "", tag)]
    if c.value is not None and c.kind != "suffices":
        return [Edit(c.value[0], c.value[1], "sorry", tag)]
    return []


def skeleton_edits(tree: PlanTree) -> list[Edit]:
    return [e for it in tree.claims() for e in claim_edits(tree, it)]


def _delete_end(text: str, end: int) -> int:
    k = end
    while k < len(text) and text[k] in " \t":
        k += 1
    return k + 1 if k < len(text) and text[k] == ";" else end


def removal_edits(tree: PlanTree, item_id: int) -> list[Edit] | None:
    """Skeleton with the claim deleted; None when deleting would leave an empty block."""
    it = tree.items[item_id]
    blk = tree.blocks[it.block]
    c = it.claim
    gone = {it.id} | ({c.bullet_item} if c.bullet_item is not None else set())
    if blk.kind == "calc" or all(x.id in gone for x in blk.items):
        return None
    edits = [e for other in tree.claims() if other.id != item_id for e in claim_edits(tree, other)]
    edits.append(Edit(it.start, _delete_end(tree.text, it.end), "", f"rm{it.id}"))
    if c.bullet_item is not None:
        b = tree.items[c.bullet_item]
        edits.append(Edit(b.start, b.end, "", f"rm{it.id}"))
    return edits
