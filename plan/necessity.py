"""Decides from the text alone whether a claim is used later: by name (`h`, `h.1`, `this`), or
possibly by a tactic that reads the whole local context (linarith, simp_all, ...), in which case
the answer is 'implicit' and only the removal compile can settle it."""
from __future__ import annotations

from plan.tree import Item, PlanTree

CONTEXT_READERS = {
    "linarith", "nlinarith", "positivity", "omega", "simp_all", "assumption", "aesop", "tauto",
    "trivial", "contradiction", "simpa", "field_simp", "gcongr", "bound", "polyrith", "exact?",
    "apply?", "interval_cases", "subst_vars", "assumption_mod_cast", "apply_assumption",
    "solve_by_elim", "decide", "norm_num1", "continuity", "measurability", "itauto", "cases_type",
    "linarith!", "nlinarith!", "simp_arith", "fin_cases", "aesop?", "simp_all?", "exact_mod_cast",
    "rwa", "use", "exists", "assumption'", "cc", "simp", "norm_num", "simp?", "field_simp?",
}


def _refers(tok_text: str, names: tuple[str, ...]) -> bool:
    return any(tok_text == n or tok_text.startswith(n + ".") for n in names)


def _reads_context(toks, k: int) -> bool:
    t = toks[k]
    if t.text in CONTEXT_READERS or t.text == "‹":
        return True
    return t.text == "*" and k > 0 and toks[k - 1].text in ("at", "[", ",")


def scope_tokens(tree: PlanTree, it: Item, through_rebinding: bool = False) -> list:
    """Tokens that can see the claim's hypothesis by name: up to and including a rebinding of its
    name. With through_rebinding, the whole rest of the block (a shadowed hypothesis is still in the
    context, so linarith-style tactics can still use it)."""
    c = it.claim
    if c.kind == "suffices":
        return [t for t in tree.toks[it.tok_lo:it.tok_hi] if t.start >= c.stmt[1]]
    blk = tree.blocks[it.block]
    out, after = [], False
    for other in blk.items:
        if other.id == it.id:
            after = True
            continue
        if not after or other.id == c.bullet_item:
            continue
        oc = other.claim
        toks = tree.toks[other.tok_lo:other.tok_hi]
        if not through_rebinding and oc and len(c.names) == 1 and c.names == oc.names and oc.kind != "calc_step":
            out.extend(t for t in toks if t.start >= oc.stmt[1])
            break
        out.extend(toks)
    return out


def usage(tree: PlanTree, it: Item) -> str:
    """used | implicit | unused."""
    c = it.claim
    if c.kind == "calc_step" or c.uses_rfl or not c.names:
        return "used"
    toks = scope_tokens(tree, it)
    if any(t.kind == "ident" and _refers(t.text, c.names) for t in toks):
        return "used"
    wide = scope_tokens(tree, it, through_rebinding=True)
    if any(_reads_context(wide, k) for k in range(len(wide))):
        return "implicit"
    return "unused"
