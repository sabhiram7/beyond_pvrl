"""Unused-claim detection and error attribution (block-local and PVRL-linear)."""
from plan.attribution import attribute, block_status, linear_status
from plan.layout import parse_proof
from plan.necessity import usage


def _use(p):
    t = parse_proof(p)
    return {it.claim.names[0]: usage(t, it) for it in t.claims()}


def test_usage_by_name_dotted_and_context_readers():
    u = _use("\n  have a : x > 0 := h₀\n  have b : x ≥ 0 := le_of_lt a\n  have c : x ≠ 0 := by positivity\n"
             "  have d : x < 3 := sorry\n  exact b.trans (le_refl _)")
    assert u == {"a": "used", "b": "used", "c": "unused", "d": "unused"}
    u2 = _use("\n  have a : x > 0 := h₀\n  nlinarith [h₁]")
    assert u2 == {"a": "implicit"}


def test_shadowed_this_is_unused():
    t = parse_proof("\n  have : x > 0 := h₀\n  have : x ≥ 0 := by exact le_of_lt this\n  exact this")
    a, b = t.claims()
    assert usage(t, a) == "used" and usage(t, b) == "used"
    t2 = parse_proof("\n  have : x > 0 := h₀\n  have : x ≥ 0 := sorry\n  exact this")
    assert usage(t2, t2.claims()[0]) == "unused"


def test_suffices_scope_is_its_by_part():
    t = parse_proof("\n  suffices h : x ≤ 2 by exact h\n  sorry")
    assert usage(t, t.claims()[0]) == "used"
    t = parse_proof("\n  suffices h : x ≤ 2 by exact h₀\n  exact h")
    assert usage(t, t.claims()[0]) == "unused"


P = """
  have h1 : x ≤ 1 := by
    norm_num
    nlinarith [h₀]
  have h2 : x ≥ 2 := by nlinarith
  linarith
"""


def _pos(p, needle):
    return p.index(needle)


def test_sibling_blocks_are_independent_but_linear_rule_propagates():
    t = parse_proof(P)
    ev = attribute(t, [(_pos(P, "nlinarith [h₀]"), "linarith failed"), (P.rindex("linarith"), "linarith failed")])
    st = block_status(t, ev)
    heads = {it.id: it.head for it in t.items.values()}
    by_head = {}
    for i, s in st.items():
        by_head.setdefault(heads[i], []).append(s)
    assert by_head["norm_num"] == ["ok"]
    assert sorted(by_head["nlinarith"]) == ["err", "ok"]
    lin = linear_status(t, ev)
    h2_body = t.claims()[1].blocks[0].items[0].id
    assert st[h2_body] == "ok" and lin[h2_body] == "err"


def test_items_after_an_error_in_the_same_block_are_skipped():
    p = "\n  norm_num at h₀\n  have h : x ≤ 1 := by linarith\n  linarith"
    t = parse_proof(p)
    st = block_status(t, attribute(t, [(p.index("norm_num"), "simp made no progress")]))
    assert [st[it.id] for it in t.root.items] == ["err", "after", "after"]


def test_unsolved_goals_at_prefix_or_by_blames_the_last_item():
    t = parse_proof(P)
    st = block_status(t, attribute(t, [(-5, "unsolved goals\n⊢ x = 2")]))
    assert st[t.root.items[-1].id] == "open"
    st = block_status(t, attribute(t, [(P.index("by\n"), "unsolved goals\n⊢ x ≤ 1")]))
    body = t.claims()[0].blocks[0].items
    assert [st[i.id] for i in body] == ["ok", "open"]
    st = block_status(t, attribute(t, [(P.index("have h1"), "unsolved goals\n⊢ x ≤ 1")]))
    assert [st[i.id] for i in body] == ["ok", "open"]


def test_rebound_name_header_is_not_a_use_and_rwa_reads_context():
    t = parse_proof("\n  have h : x > 0 := h₀\n  have h : x ≥ 0 := sorry\n  exact h")
    assert usage(t, t.claims()[0]) == "unused"
    t = parse_proof("\n  have h : x > 0 := h₀\n  rwa [h₁]")
    assert usage(t, t.claims()[0]) == "implicit"


def test_shadowed_claim_is_still_visible_to_context_readers():
    t = parse_proof("\n  have : x > 0 := h₀\n  have : x ≥ 0 := sorry\n  nlinarith")
    assert usage(t, t.claims()[0]) == "implicit"
