"""Lexer: comments, strings, brackets, columns."""
from plan.lexer import code_tokens, tokenize


def test_comments_and_strings_are_single_tokens():
    toks, ok = tokenize('a -- c (\n/- x /- y -/ ( -/ "s ( --" b')
    assert ok
    kinds = [(t.kind, t.text) for t in toks]
    assert kinds[0] == ("ident", "a") and kinds[1][0] == "comment"
    assert ("str", '"s ( --"') in kinds and kinds[-1] == ("ident", "b")


def test_depth_and_unbalanced():
    toks, ok = tokenize("f (a [b] ⟨c, d⟩)")
    assert ok
    d = {t.text: t.depth for t in toks}
    assert d["f"] == 0 and d["a"] == 1 and d["b"] == 2 and d["c"] == 2
    assert not tokenize("nlinarith [sq_nonneg (a - b)")[1]


def test_multichar_symbols_and_identifiers():
    texts = [t.text for t in code_tokens(tokenize("h.1 := by t <;> u => Nat.succ_le_iff x' h₀ ≤")[0])]
    assert texts == ["h.1", ":=", "by", "t", "<;>", "u", "=>", "Nat.succ_le_iff", "x'", "h₀", "≤"]


def test_columns_line_start_and_col0():
    toks = code_tokens(tokenize(" nlinarith\n  -- note\n  linarith", col0=10)[0])
    assert (toks[0].col, toks[0].line_start) == (11, True)
    assert (toks[1].text, toks[1].col, toks[1].line_start) == ("linarith", 2, True)
