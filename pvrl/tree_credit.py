"""Tree-PVRL: PVRL's credit with the first-error rule run on the proof's block tree (plan/layout.py)
instead of the linear tactic order. Tactics, scores, span-containment attribution, the outcome term and
first-token placement are pvrl.credit's; only the set of tactics that get d2 changes. An error thrown by a
tactic marks that tactic and what Lean skipped because of it: the rest of the innermost enclosing block
that recovers (have/suffices bodies, bullets, case and match arms), or the rest of the proof when no such
block encloses it. `unsolved goals` at a nested block's opener marks only the tactic owning the opener.
Without nested blocks this is exactly PVRL.
"""
from __future__ import annotations

from dataclasses import replace

from common.code import banned_hits, build_code, line_starts, offset_of
from plan.attribution import UNSOLVED, locate
from plan.code import column_at, is_parse_error
from plan.layout import parse_proof
from plan.tree import RECOVERING_KINDS, PlanTree
from pvrl.credit import Analysis, PvrlConfig, compute_with_info
from pvrl.credit import analyse as linear_analyse
from pvrl.segment import Tactic, contains


def error_events(vr, code: str, off: int, proof: str) -> list[tuple[int, str]]:
    """(proof position, text) of every error PVRL attributes, banned constructs included, clamped as PVRL does."""
    starts = line_starts(code)
    out = [(offset_of(starts, m["line"], m["col"]) - off, str(m.get("text", "")))
           for m in vr.messages if m.get("severity") == "error" and m.get("line") is not None]
    out += [(p, "banned") for _, p in banned_hits(proof)]
    n = len(proof)
    return sorted((min(p, max(n - 1, 0)), t) for p, t in out if 0 <= p <= n)


def parent_block(tree: PlanTree, b: int) -> int | None:
    p = tree.blocks[b].parent_item
    return None if p is None else tree.items[p].block


def home_block(tree: PlanTree, pos: int) -> int:
    """The block whose sequence the tactic or error at pos belongs to; a block's opener belongs to its owner's block."""
    kind, ident = locate(tree, pos)
    if kind == "item":
        return tree.items[ident].block
    return parent_block(tree, ident) if tree.blocks[ident].parent_item is not None else ident


def at_opener(tree: PlanTree, pos: int, text: str) -> bool:
    """The error says a nested block ended with goals open: Lean ran the block to its end and recovered."""
    kind, ident = locate(tree, pos)
    if kind == "block":
        return tree.blocks[ident].parent_item is not None and text.startswith(UNSOLVED)
    return text.startswith(UNSOLVED) and bool(tree.items[ident].blocks)


def under(tree: PlanTree, b: int | None, top: int) -> bool:
    while b is not None:
        if b == top:
            return True
        b = parent_block(tree, b)
    return False


def skip_end(tree: PlanTree, b: int) -> int:
    """End of the text Lean skips when a tactic of block b throws: the first recovering block's end."""
    while tree.blocks[b].kind not in RECOVERING_KINDS:
        up = parent_block(tree, b)
        if up is None:
            return len(tree.text) + 1
        b = up
    return tree.blocks[b].end


def blame(tree: PlanTree, tactics: list[Tactic], homes: list[int], pos: int, text: str):
    """(tactic index, end of the skipped text or None) for one error, None when no tactic contains it.
    Looks for the earliest containing tactic in the error's own block first, then in enclosing blocks."""
    level, recovered = home_block(tree, pos), at_opener(tree, pos, text)
    while level is not None:
        hits = [k for k, t in enumerate(tactics) if contains(t, pos) and under(tree, homes[k], level)]
        if hits:
            return hits[0], None if recovered else skip_end(tree, level)
        recovered = recovered or tree.blocks[level].kind in RECOVERING_KINDS
        level = parent_block(tree, level)
    return None


def tree_phis(tree: PlanTree, tactics: list[Tactic], errors: list[tuple[int, str]], cfg: PvrlConfig) -> list[float]:
    homes = [home_block(tree, t.start) for t in tactics]
    bad: set[int] = set()
    for pos, text in errors:
        hit = blame(tree, tactics, homes, pos, text)
        if hit is None:
            continue
        k, end = hit
        bad.add(k)
        if end is not None:
            s = tactics[k].start
            bad |= {i for i, t in enumerate(tactics) if s <= t.start < end}
    return [cfg.d2 if i in bad else cfg.d1 for i in range(len(tactics))]


def analyse(r, cfg: PvrlConfig) -> Analysis:
    an = linear_analyse(r, cfg)
    if an.no_process or an.first_error is None or not cfg.first_error or cfg.attrib != "contain":
        return an
    vr, proof = r.verify, r.proof
    if any(is_parse_error(m) for m in vr.messages):
        return an
    code, off = (r.code, r.proof_offset) if r.code else build_code(r, proof)
    tree = parse_proof(proof, column_at(code, off))
    if tree.anomalies:
        return an
    return replace(an, phis=tree_phis(tree, an.tactics, error_events(vr, code, off, proof), cfg))


def compute_token_advantages(group, verifier=None, cfg: PvrlConfig = PvrlConfig()):
    return compute_with_info(group, verifier, cfg, analyse)[0]


def factory(**kwargs):
    cfg = PvrlConfig(**kwargs)
    return lambda group, verifier=None, _cfg=None: compute_token_advantages(group, verifier, cfg)
