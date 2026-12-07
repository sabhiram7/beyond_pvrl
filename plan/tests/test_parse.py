"""Plan-tree parser: layout, claims, gradedness."""
from plan.layout import parse_proof


def _claims(tree, graded=True):
    return [(it.claim.kind, it.claim.names, it.claim.stmt_text) for it in tree.claims(graded)]


def _heads(block):
    return [it.head for it in block.items]


P1 = """
  intro y hy
  have h1 : x ^ 2 ≥ 0 := by positivity
  have h2 (n : ℕ) : x ≤ 3 := by
    nlinarith [sq_nonneg (x - 1),
      sq_nonneg x]
  -- a comment at a lower column
 -- and one at col 1
  obtain ⟨k, hk⟩ : ∃ k, x = 2 * k := by
    exact ⟨x / 2, by ring⟩
  nlinarith [h1, h2 0, hk]
"""


def test_root_items_and_bodies():
    t = parse_proof(P1)
    assert t.anomalies == []
    assert _heads(t.root) == ["intro", "have", "have", "obtain", "nlinarith"]
    h2 = t.root.items[2]
    assert h2.blocks[0].kind == "body" and _heads(h2.blocks[0]) == ["nlinarith"]
    assert h2.claim.binders == "(n : ℕ)"
    assert _claims(t) == [("have", ("h1",), "x ^ 2 ≥ 0"), ("have", ("h2",), "x ≤ 3"),
                          ("obtain", ("k", "hk"), "∃ k, x = 2 * k")]


def test_semicolon_belongs_to_nested_by():
    t = parse_proof("\n  have h : x < 5 := by norm_num; linarith\n  intro z; exact z")
    assert _heads(t.root) == ["have", "intro", "exact"]
    assert _heads(t.root.items[0].blocks[0]) == ["norm_num", "linarith"]


def test_bullets_cases_and_alternatives():
    p = """
  constructor
  · have h3 : x < 5 := by linarith
    linarith
  · nlinarith
  case inr h =>
    simp
  induction n with
  | zero => simp
  | succ n ih =>
    have h4 : n + 1 > 0 := by omega
    omega
"""
    t = parse_proof(p)
    assert t.anomalies == []
    assert _heads(t.root) == ["constructor", "·", "·", "case", "induction"]
    b1 = t.root.items[1].blocks[0]
    assert b1.kind == "bullet" and _heads(b1) == ["have", "linarith"]
    assert t.root.items[3].blocks[0].kind == "case"
    alts = t.root.items[4].blocks
    assert [b.kind for b in alts] == ["alt", "alt"] and _heads(alts[1]) == ["have", "omega"]
    assert [c[1] for c in _claims(t)] == [("h3",), ("h4",)]


def test_calc_steps_are_claims_with_explicit_relations():
    p = """
  calc x = 1 + 1 := by sorry
    _ ≤ y + 3 := by nlinarith
    _ < 9 := by
      norm_num
"""
    t = parse_proof(p)
    steps = t.root.items[0].blocks[0].items
    assert [s.claim.kind for s in steps] == ["calc_step"] * 3
    assert steps[1].claim.calc_lhs == "1 + 1 ≤ y + 3"
    assert steps[2].claim.calc_lhs == "y + 3 < 9"
    assert steps[0].claim.graded and steps[2].blocks[0].items[0].head == "norm_num"


def test_calc_step_with_only_numerals_is_not_testable():
    t = parse_proof("\n  calc x = 1 + 1 := by sorry\n    _ = 2 := by norm_num\n")
    steps = t.root.items[0].blocks[0].items
    assert steps[0].claim.truth_testable and not steps[1].claim.truth_testable


def test_suffices_and_novalue_have():
    p = """
  suffices h : x ≤ 2 by linarith
  have hx : x > 0
  · linarith
  nlinarith [hx]
"""
    t = parse_proof(p)
    kinds = [(it.claim.kind, it.claim.value_kind, it.claim.graded) for it in t.claims(False)]
    assert kinds == [("suffices", "rest", True), ("have_novalue", "bullet", True)]
    assert t.root.items[0].blocks[0].kind == "suffices_by"


def test_ungraded_claims():
    p = """
  have := h₀
  have h : _ ≤ 3 := by linarith
  have h5 : x < 5 := by
    have h6 : x < 4 := by linarith
    linarith
  all_goals have h7 : x = x := rfl
  have h8 : x < 9
  nlinarith
"""
    t = parse_proof(p)
    reasons = {it.claim.names[0]: it.claim.reason for it in t.claims(False)}
    assert reasons["h"] == "hole in statement"
    assert reasons["h6"] == "nested inside another proof"
    assert reasons["h8"] == "no value and no bullet"
    assert reasons["h5"] == ""
    assert "h7" not in reasons
    assert t.root.items[0].claim is None


def test_first_tactic_on_by_line_uses_code_columns():
    t = parse_proof(" have h : x < 3 := by linarith\n  linarith", col0=60)
    assert "misaligned" in " ".join(t.anomalies)
    t2 = parse_proof(" nlinarith [h₀,\n    h₁]", col0=60)
    assert t2.anomalies == [] and _heads(t2.root) == ["nlinarith"]


def test_anomalies_for_truncated_and_misaligned():
    assert "unbalanced brackets" in parse_proof("\n  nlinarith [sq_nonneg (x - 1),").anomalies
    t = parse_proof("\n    norm_num\n  linarith")
    assert any("misaligned" in a for a in t.anomalies)


def test_combinators_stay_one_item():
    t = parse_proof("\n  constructor <;> nlinarith [h₀]\n  <;> linarith\n  rcases h with ⟨a, b⟩ | c")
    assert _heads(t.root) == ["constructor", "rcases"]


def test_have_pattern_and_anonymous():
    t = parse_proof("\n  have : x > 0 := h₀\n  have ⟨a, rfl⟩ : ∃ a, x = a := ⟨x, rfl⟩\n  simp")
    cl = t.claims()
    assert cl[0].claim.names == ("this",) and cl[0].claim.value_kind == "term"
    assert cl[1].claim.uses_rfl and cl[1].claim.names == ("a",)


def test_leading_combinator_lines_continue_the_tactic():
    t = parse_proof("\n  norm_num [h₀]\n  <;> nlinarith [h₁]\n  <;> linarith\n  constructor <;>\n  simp")
    assert _heads(t.root) == ["norm_num", "constructor"]


def test_nested_alternatives_stay_inside_their_alternative():
    p = ("\n  induction n with\n  | zero => simp\n  | succ n ih =>\n    cases n with\n    | zero => simp\n"
         "    | succ m => omega\n")
    t = parse_proof(p)
    outer = t.root.items[0].blocks
    assert len(outer) == 2 and len(outer[1].items[0].blocks) == 2


def test_match_and_closing_bracket_lines():
    t = parse_proof("\n  exact match h with\n  | .inl a => a\n  | .inr b => b\n  nlinarith [a,\n  b\n  ]\n  simp")
    assert _heads(t.root) == ["exact", "nlinarith", "simp"]
