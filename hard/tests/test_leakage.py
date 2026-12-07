"""Checks that statement normalisation catches renamed and reordered copies and leaves different ones alone."""
from hard.leakage import Index, bag_key, goal_key
from hard.sources import stmt_class, to_statement

BASE = "theorem mathd_algebra_1 (x y : ℝ) (h₀ : 3 * x + y = 7) (h₁ : x - y = 1) : x ^ 2 + y ^ 2 + x * y = 7 / 2 + 17 / 8 := by\n"


def idx():
    return Index([BASE])


def test_exact():
    assert idx().rule("theorem other (x y : ℝ) (h₀ : 3 * x + y = 7) (h₁ : x - y = 1) : x ^ 2 + y ^ 2 + x * y = 7 / 2 + 17 / 8 := by") == "exact"


def test_renamed_reordered():
    s = "theorem w (a b : ℝ) (h2 : a - b = 1) (h1 : 3 * a + b = 7) : a ^ 2 + b ^ 2 + a * b = 7 / 2 + 17 / 8 := by"
    assert idx().rule(s) is not None


def test_same_goal():
    s = "theorem w (u v : ℝ) (h : u = 1) : u ^ 2 + v ^ 2 + u * v = 7 / 2 + 17 / 8 := by"
    assert idx().rule(s) is not None


def test_ge_le_flip_normalised():
    assert goal_key("theorem a (x : ℝ) : 2 * x ≥ 1 := by") == goal_key("theorem b (x : ℝ) : 2 * x ≤ 1 := by")


def test_different_statement_kept():
    s = "theorem w (n : ℕ) (h : 0 < n) : n ^ 3 % 7 ≠ 3 := by"
    assert idx().rule(s) is None


def test_bag_ignores_hypothesis_names():
    a = "theorem a (x : ℝ) (h : x = 1) (k : x < 2) : x = 1 := by"
    b = "theorem b (x : ℝ) (k : x < 2) (zz : x = 1) : x = 1 := by"
    assert bag_key(a) != "" and bag_key(a) == bag_key(b)


def test_to_statement():
    assert to_statement("theorem t (a : ℝ) : a = a  :=  by sorry") == "theorem t (a : ℝ) : a = a := by"
    assert to_statement("theorem t : 1 = 1 := by\n") == "theorem t : 1 = 1 := by"


def test_class():
    assert stmt_class("theorem t (a b : ℝ) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by") == "inequality"
    assert stmt_class("theorem t (n : ℕ) : n % 2 = 0 ∨ n % 2 = 1 := by") == "number_theory"
