"""Reads the header of claim-making tactics (`have`, `replace`, `obtain`, `suffices`, `calc` steps):
the names bound, the statement P and where its proof sits; then decides which claims are graded.
A claim is graded only if its statement is fully explicit, so replacing its proof by `sorry`
cannot change how P elaborates."""
from __future__ import annotations

import re

from plan.lexer import Token
from plan.tree import Claim, Item, PlanTree

RELATIONS = ("=", "≠", "≤", "<", "≥", ">", "↔", "∣", "≡")
NOT_NAMES = {"rfl", "_", "-"}
SKIP_ANCESTORS = ("body", "suffices_by", "calc")


def clean_text(text: str) -> str:
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)
    text = re.sub(r"--[^\n]*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _base_find(toks: list[Token], lo: int, hi: int, texts, base: int) -> int | None:
    return next((k for k in range(lo, hi) if toks[k].depth == base and toks[k].text in texts), None)


def _span_text(text: str, toks: list[Token], lo: int, hi: int) -> str:
    return clean_text(text[toks[lo].start:toks[hi - 1].end]) if lo < hi else ""


def _names(toks: list[Token], lo: int, hi: int) -> tuple[tuple[str, ...], bool, int]:
    """Names bound by the header tokens lo..hi; returns (names, uses_rfl, index where binders start)."""
    if lo >= hi:
        return ("this",), False, hi
    first = toks[lo]
    if first.kind == "ident" and first.text not in NOT_NAMES:
        return (first.text,), False, lo + 1
    idents = [t.text for t in toks[lo:hi] if t.kind == "ident"]
    names = tuple(n for n in idents if n not in NOT_NAMES)
    return names, "rfl" in idents, hi


def _has_hole(toks: list[Token], lo: int, hi: int) -> bool:
    return any(t.text == "_" or t.text.startswith("?") for t in toks[lo:hi])


def parse_claim(toks: list[Token], i: int, j: int, text: str) -> tuple[Claim | None, int | None]:
    """Returns (claim or None, index of the `by` token opening a nested body, if any)."""
    head, base = toks[i].text, toks[i].depth
    assign = _base_find(toks, i + 1, j, (":=",), base)
    stop = assign if assign is not None else j
    if head == "suffices":
        opener = _base_find(toks, i + 1, j, ("by", "from"), base)
        stop = opener if opener is not None else j
    colon = _base_find(toks, i + 1, stop, (":",), base)
    body = None
    if head != "suffices" and assign is not None and assign + 1 < j and toks[assign + 1].text == "by":
        body = assign + 1
    if head == "suffices" and stop < j and toks[stop].text == "by":
        body = stop
    if colon is None:
        return None, body
    names, rfl, bind_at = _names(toks, i + 1, colon)
    binders = _span_text(text, toks, bind_at, colon)
    s_lo, s_hi = colon + 1, stop
    if s_lo >= s_hi:
        return None, body
    claim = Claim(kind=head, names=names, uses_rfl=rfl,
                  stmt=(toks[s_lo].start, toks[s_hi - 1].end),
                  stmt_text=_span_text(text, toks, s_lo, s_hi), binders=binders,
                  value=None, value_kind="none")
    if head == "suffices":
        claim.value_kind = "rest" if stop < j else "none"
        if stop >= j:
            claim.reason = "suffices without by/from"
    elif assign is None:
        claim.kind = "have_novalue"
    elif assign + 1 < j:
        claim.value = (toks[assign + 1].start, toks[j - 1].end)
        claim.value_kind = "by" if body is not None else "term"
    else:
        claim.reason = "empty value"
    if _has_hole(toks, s_lo, s_hi):
        claim.reason = claim.reason or "hole in statement"
    claim.truth_testable = not any(t.text in ("by", "‹") for t in toks[s_lo:s_hi])
    return claim, body


def parse_calc_step(toks: list[Token], s: int, e: int, prev_rhs: str | None, text: str):
    """Returns (claim or None, body `by` index or None, this step's right-hand side text)."""
    base = toks[s].depth
    assign = _base_find(toks, s, e, (":=",), base)
    if assign is None:
        return None, None, None
    rel = _base_find(toks, s, assign, RELATIONS, base)
    body = assign + 1 if assign + 1 < e and toks[assign + 1].text == "by" else None
    if rel is None:
        return None, body, None
    lhs = _span_text(text, toks, s, rel)
    rhs = _span_text(text, toks, rel + 1, assign)
    op = toks[rel].text
    claim = Claim(kind="calc_step", names=(), uses_rfl=False,
                  stmt=(toks[s].start, toks[assign - 1].end),
                  stmt_text=_span_text(text, toks, s, assign), binders="",
                  value=(toks[assign + 1].start, toks[e - 1].end) if assign + 1 < e else None,
                  value_kind="by" if body is not None else "term")
    if claim.value is None:
        claim.reason = "empty value"
    first_is_hole = toks[s].text == "_"
    if _has_hole(toks, s + 1 if first_is_hole else s, assign):
        claim.reason = claim.reason or "hole in statement"
    real_lhs = prev_rhs if first_is_hole else lhs
    has_var = any(t.kind == "ident" and t.text != "_" for t in toks[s:assign]) or bool(re.search(r"[^\W\d]", real_lhs or ""))
    claim.truth_testable = not first_is_hole and op != "≡" and has_var and \
        not any(t.text in ("by", "‹") for t in toks[s:assign])
    claim.calc_lhs = f"{real_lhs} {op} {rhs}" if real_lhs is not None else None
    return claim, body, rhs


def attach_novalue_bullets(items: list[Item]) -> None:
    for a, it in enumerate(items):
        c = it.claim
        if c is None or c.kind != "have_novalue":
            continue
        nxt = items[a + 1] if a + 1 < len(items) else None
        if nxt is not None and nxt.container and nxt.head in ("·", "."):
            c.bullet_item, c.value_kind = nxt.id, "bullet"
        else:
            c.reason = c.reason or "no value and no bullet"


def mark_graded(tree: PlanTree) -> None:
    proof_bullets = {it.claim.bullet_item for it in tree.items.values()
                     if it.claim and it.claim.bullet_item is not None}
    for it in tree.items.values():
        c = it.claim
        if c is None or c.reason:
            continue
        chain = tree.ancestors(it.id)
        if c.kind == "calc_step":
            chain = chain[1:]
        if any(b.kind in SKIP_ANCESTORS or b.parent_item in proof_bullets for b in chain):
            c.reason = "nested inside another proof"
            continue
        c.graded = True
