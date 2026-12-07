"""Sanity checks for the verifier: a good proof passes; sorry, a custom axiom and a changed statement fail."""
import sys

from verifier.session import make_config, run_proof, start

STATEMENT = "theorem t1 (a b : ℕ) (h : a = b) : b = a := by"
CASES = {
    "good": (STATEMENT + "\n  exact h.symm", True),
    "good_nlinarith": (
        "theorem t2 (x : ℝ) : 0 ≤ x ^ 2 := by\n  nlinarith [sq_nonneg x]", True),
    "sorry": (STATEMENT + "\n  sorry", False),
    "axiom": (
        "axiom bad : ∀ a b : ℕ, a = b\n" + STATEMENT + "\n  exact bad b a", False),
    "native_decide": (
        "theorem t3 : 2 + 2 = 4 := by\n  native_decide", False),
    "wrong": (STATEMENT + "\n  omega\n  omega", False),
}


def statement_of(code):
    return code.split(":= by")[0] + ":= by" if ":= by" in code else code


def main():
    server, env = start(make_config())
    bad = 0
    for name, (code, expected) in CASES.items():
        stmt = statement_of(code)
        r = run_proof(server, env, stmt, code)
        status = "OK " if r["ok"] == expected else "BAD"
        bad += r["ok"] != expected
        print(status, name, r)
    sys.exit(1 if bad else 0)


main()
