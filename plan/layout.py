"""Builds the plan tree from proof text using Lean 4's layout rules: a tactic block is a run of
items starting at the same column, a line indented further continues the current item, `;`
separates items unless a nested `by`/`=>` on that line has already opened an inner block."""
from __future__ import annotations

from plan.claims import attach_novalue_bullets, mark_graded, parse_calc_step, parse_claim
from plan.lexer import Token, code_tokens, tokenize
from plan.tree import CLAIM_HEADS, Block, Item, PlanTree

ARROW_HEADS = ("case", "case'", "next")
ALT_HEADS = ("induction", "cases", "match")
OPAQUE_HEADS = ("all_goals", "any_goals", "try", "repeat", "first", "iterate", "focus",
                "on_goal", "conv", "set_option", "classical", "with_reducible")


class _Builder:
    def __init__(self, toks: list[Token], text: str):
        self.toks, self.text = toks, text
        self.blocks: dict[int, Block] = {}
        self.items: dict[int, Item] = {}
        self.anomalies: list[str] = []

    def block(self, lo: int, hi: int, kind: str, header, parent_item) -> Block:
        b = Block(len(self.blocks), kind, self.toks[lo].col if lo < hi else -1,
                  header=header, parent_item=parent_item)
        self.blocks[b.id] = b
        if lo >= hi:
            self.anomalies.append(f"empty {kind} block")
            return b
        b.start, b.end = self.toks[lo].start, self.toks[hi - 1].end
        if kind == "calc":
            self._calc_steps(b, lo, hi)
            return b
        i = lo
        while i < hi:
            j = self._item_end(i, hi, b.col)
            if self.toks[i].line_start and self.toks[i].col != b.col:
                self.anomalies.append(f"misaligned item at char {self.toks[i].start}")
            b.items.append(self._item(i, j, b.id))
            i = j + 1 if j < hi and self.toks[j].text == ";" else j
        attach_novalue_bullets(b.items)
        return b

    def _item_end(self, i: int, hi: int, col: int) -> int:
        base, head = self.toks[i].depth, self.toks[i].text
        opened = head in ("·", ".")
        has_match = False
        k = i + 1
        while k < hi:
            t = self.toks[k]
            has_match = has_match or t.text == "match"
            if t.depth == base:
                if t.line_start and t.col <= col and not self._continues(t, k, head, col, has_match):
                    return k
                if t.text == ";" and not opened:
                    return k
                if t.text == "by" or (t.text == "=>" and (head in ARROW_HEADS + ALT_HEADS or head.startswith("conv"))):
                    opened = True
            k += 1
        return hi

    def _continues(self, t: Token, k: int, head: str, col: int, has_match: bool) -> bool:
        """Line-start tokens at the block column that still belong to the current tactic."""
        if t.text == "<;>" or self.toks[k - 1].text == "<;>" or t.kind == "close":
            return True
        return t.text == "|" and t.col == col and (head in ALT_HEADS or has_match)

    def _item(self, i: int, j: int, block_id: int) -> Item:
        t0 = self.toks[i]
        it = Item(len(self.items), t0.text, t0.start, self.toks[j - 1].end, i, j, block_id)
        self.items[it.id] = it
        head = t0.text
        if head in ("·", "."):
            it.container = True
            it.blocks.append(self.block(i + 1, j, "bullet", (t0.start, t0.end), it.id))
        elif head in ARROW_HEADS:
            k = self._find(i, j, "=>")
            if k is None:
                self.anomalies.append(f"case without => at char {t0.start}")
            else:
                it.container = True
                it.blocks.append(self.block(k + 1, j, "case", (t0.start, self.toks[k].end), it.id))
        elif head in ALT_HEADS:
            self._alternatives(it, i, j)
        elif head == "calc":
            it.blocks.append(self.block(i + 1, j, "calc", None, it.id))
        elif head in CLAIM_HEADS:
            it.claim, body = parse_claim(self.toks, i, j, self.text)
            if body is not None:
                kind = "suffices_by" if head == "suffices" else "body"
                k = body
                it.blocks.append(self.block(k + 1, j, kind, (self.toks[k].start, self.toks[k].end), it.id))
        return it

    def _find(self, i: int, j: int, text: str) -> int | None:
        base = self.toks[i].depth
        return next((k for k in range(i + 1, j) if self.toks[k].depth == base and self.toks[k].text == text), None)

    def _alternatives(self, it: Item, i: int, j: int) -> None:
        base = self.toks[i].depth
        bars = [k for k in range(i + 1, j) if self.toks[k].text == "|" and self.toks[k].line_start
                and self.toks[k].depth == base]
        starts = [k for k in bars if self.toks[k].col == self.toks[bars[0]].col] if bars else []
        for a, k in enumerate(starts):
            end = starts[a + 1] if a + 1 < len(starts) else j
            arrow = next((m for m in range(k, end) if self.toks[m].text == "=>" and self.toks[m].depth == base), None)
            if arrow is None:
                self.anomalies.append(f"alternative without => at char {self.toks[k].start}")
                continue
            it.blocks.append(self.block(arrow + 1, end, "alt", (self.toks[k].start, self.toks[arrow].end), it.id))

    def _calc_steps(self, b: Block, lo: int, hi: int) -> None:
        base = self.toks[lo].depth
        cands = [k for k in range(lo, hi) if self.toks[k].line_start and self.toks[k].depth == base]
        under = [k for k in cands if self.toks[k].text == "_"]
        step_col = self.toks[under[0]].col if under else (self.toks[cands[0]].col if cands else -1)
        starts = sorted({lo} | {k for k in cands if self.toks[k].col == step_col})
        prev_rhs = None
        for a, s in enumerate(starts):
            e = starts[a + 1] if a + 1 < len(starts) else hi
            it = Item(len(self.items), self.toks[s].text, self.toks[s].start, self.toks[e - 1].end, s, e, b.id)
            self.items[it.id] = it
            it.claim, body, prev_rhs = parse_calc_step(self.toks, s, e, prev_rhs, self.text)
            if body is not None:
                it.blocks.append(self.block(body + 1, e, "body", (self.toks[body].start, self.toks[body].end), it.id))
            b.items.append(it)


def _link_parents(tree: PlanTree) -> None:
    for it in tree.items.values():
        for b in it.blocks:
            b.parent_item = it.id


def parse_proof(text: str, col0: int = 0) -> PlanTree:
    """Parse the proof text (everything after `:= by`). col0 is the column of text[0] in the
    full Lean file, which matters when the first tactic sits on the `by` line."""
    raw, balanced = tokenize(text, col0)
    toks = code_tokens(raw)
    builder = _Builder(toks, text)
    if not balanced:
        builder.anomalies.append("unbalanced brackets")
    root = builder.block(0, len(toks), "root", None, None)
    tree = PlanTree(text, root, builder.blocks, builder.items, builder.anomalies, toks)
    _link_parents(tree)
    mark_graded(tree)
    return tree

