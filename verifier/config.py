"""Paths, the Lean header and the axiom whitelist used by the proof verifier."""
import os

MATHLIB_DIR = os.environ.get("ARL_MATHLIB_DIR", "/data/mathlib4")

HEADER = (
    "import Mathlib\nimport Aesop\nset_option maxHeartbeats 0\n"
    "open BigOperators Real Nat Topology Rat\n"
)

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

TIMEOUT_S = 15.0
RECYCLE_AFTER = 150
