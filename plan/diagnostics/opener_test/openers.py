"""The forced openers: a tactic prefix written after `:= by` that the model continues, and a one-line
strategy comment with the same intent. Picked from the first tactics of passing base proofs on
MiniF2F-valid and the hard-run screen (first_tactics.py) plus the usual competition strategy families.
Prefixes end on a token boundary (no trailing space) so the model writes the arguments itself."""
from __future__ import annotations

OPENERS = {
    "interval_cases": ("  interval_cases", "bound the variables, then case-split with interval_cases"),
    "have_bound": ("  have h_bound :", "first prove an explicit bound on each variable with have, then finish"),
    "omega": ("  omega", "reduce to linear integer arithmetic and close it with omega"),
    "norm_num": ("  norm_num", "compute directly with norm_num, simp and decide"),
    "nlinarith_sq": ("  nlinarith [sq_nonneg (", "nlinarith with sq_nonneg hints on the right squares"),
    "induction": ("  induction", "induction on the natural-number variable"),
    "by_contra": ("  by_contra", "argue by contradiction with by_contra or contrapose!"),
    "rcases": ("  rcases", "destructure the hypotheses with rcases or obtain and split into cases"),
    "field_simp": ("  field_simp", "clear denominators with field_simp, then ring_nf or nlinarith"),
    "simp_all": ("  simp_all", "simplify all hypotheses and the goal with simp_all, then finish"),
    "use": ("  use", "give an explicit witness with use, then check it"),
    "rw": ("  rw [", "substitute the given equations with rw or subst, then compute"),
}
STYLES = ("prefix", "comment")


def prefill(opener: str, style: str) -> str:
    """Text appended to the prompt after `:= by\\n`; it becomes the start of the proof."""
    if opener == "free":
        return ""
    tactic, plan = OPENERS[opener]
    return tactic if style == "prefix" else f"  -- Strategy: {plan}\n"


def cells() -> list[tuple[str, str]]:
    return [(o, s) for o in OPENERS for s in STYLES]
