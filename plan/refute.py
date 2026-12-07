"""Builds refutation attempts and reads their results. Before each tested claim P the skeleton gets
three kinds of inserted, self-cleaning `have`s: a proof of ¬P by automation, a proof of False from
the same context (if that succeeds the context is already inconsistent and ¬P proves nothing about
P), and a `slim_check` search for a counterexample. Each attempt ends with a `trace` marker, so an
attempt that Lean never reached counts as failed rather than as an error-free success."""
from __future__ import annotations

from dataclasses import dataclass

from plan.edits import Edit
from plan.tree import Item, PlanTree

NEG_CLOSERS = ("omega", "linarith", "nlinarith", "(norm_num at plan_h; done)", "(simp at plan_h; done)")
FALSE_CLOSERS = ("contradiction", "linarith", "omega", "nlinarith", "(norm_num at *; done)",
                 "(simp at *; done)")
SC_HIT = ("Found problems",)


@dataclass(frozen=True)
class Attempt:
    kind: str  # neg | false | sc
    claim_item: int
    tag: str


def statement_for_refutation(it: Item) -> str | None:
    c = it.claim
    if c.kind == "calc_step":
        return c.calc_lhs
    return f"∀ {c.binders}, {c.stmt_text}" if c.binders else c.stmt_text


def insertion_point(tree: PlanTree, it: Item) -> Item:
    if it.claim.kind == "calc_step":
        return tree.items[tree.blocks[it.block].parent_item]
    return it


def _clear_lines(clears: tuple[str, ...]) -> list[str]:
    return [f"try clear {n}" for n in clears]


def attempt_lines(kind: str, k: int, stmt: str, clears: tuple[str, ...], hb: int,
                  sc_inst: int, sc_size: int) -> list[str]:
    name = f"plan_{kind}_{k}"
    if kind == "neg":
        neg = " | ".join(NEG_CLOSERS)
        tac = f"first | decide | (intro plan_h; first | {neg}) | (norm_num; done) | (simp; done)"
        head = f"have {name} : ¬ ({stmt}) := by"
    elif kind == "false":
        tac = f"first | {' | '.join(FALSE_CLOSERS)}"
        head = f"have {name} : False := by"
    else:
        tac = f"slim_check (config := {{ numInst := {sc_inst}, maxSize := {sc_size}, quiet := true }})"
        head = f"have {name} : {stmt} := by"
    body = ["  " + x for x in _clear_lines(clears) + [tac]]
    return [head] + body + [f"clear {name}", f'trace "plan_mark_{kind}_{k}"']


def attempt_edits(tree: PlanTree, plans: list[tuple[Item, tuple[str, ...]]], kinds: tuple[str, ...],
                  hb: int, sc_inst: int, sc_size: int) -> tuple[list[Edit], list[Attempt]]:
    """plans: (claim item, names to clear first). Every attempt is its own tagged insertion."""
    edits, attempts = [], []
    for it, clears in plans:
        stmt = statement_for_refutation(it)
        if stmt is None:
            continue
        at = insertion_point(tree, it)
        indent = " " * tree.blocks[at.block].col
        for kind in kinds:
            a = Attempt(kind, it.id, f"{kind}:{it.id}")
            lines = attempt_lines(kind, it.id, stmt, clears, hb, sc_inst, sc_size)
            attempts.append(a)
            edits.append(Edit(at.start, at.start, ("\n" + indent).join(lines) + "\n" + indent, a.tag))
    return edits, attempts


def read_attempts(attempts: list[Attempt], errors_by_tag: dict[str, list[str]],
                  markers: set[str]) -> dict[tuple[str, int], str]:
    """Outcome per (kind, claim item): proved | failed | unreached. For sc, 'proved' means a
    counterexample was found."""
    out = {}
    for a in attempts:
        key = (a.kind, a.claim_item)
        if f"plan_mark_{a.kind}_{a.claim_item}" not in markers:
            out[key] = "unreached"
            continue
        texts = errors_by_tag.get(a.tag, [])
        if a.kind == "sc":
            out[key] = "proved" if any(h in x for x in texts for h in SC_HIT) else "failed"
        else:
            out[key] = "failed" if texts else "proved"
    return out
