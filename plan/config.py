"""Settings for plan-soundness credit, with named presets of its variants."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

DEFAULT_HEADER = ("import Mathlib\nimport Aesop\nset_option maxHeartbeats 0\n"
                  "open BigOperators Real Nat Topology Rat\n\n")


@dataclass(frozen=True)
class PlanCreditConfig:
    mode: str = "plan"  # plan | leaf_outcome | block | pvrl_linear
    d1: float = -0.05  # sound step / tactic before the first error (PVRL's d1)
    d2: float = -0.1  # erroneous tactic (PVRL's d2)
    d_f: float = -0.2  # refuted claim
    d_u: float = -0.1  # unnecessary claim
    pass_phi: float = 1.0  # every unit of a passing proof, as PVRL
    use_truth: bool = True
    use_neg: bool = True
    use_slim_check: bool = True
    use_necessity: bool = True
    use_sufficiency: bool = True
    necessity_removal: bool = True
    max_removal_checks: int = 2
    max_refute_claims: int = 8
    refuted_body: str = "none"  # none: no process term on the proof of a refuted claim | leaf
    plan_placement: str = "stmt_first"  # stmt_first | claim_first
    timeout_leaf_phi: float | None = None  # leaves when the full compile timed out
    refute_heartbeats: int = 100000
    sc_num_inst: int = 100
    sc_max_size: int = 30
    skeleton_timeout: float = 20.0
    refute_timeout: float = 60.0
    removal_timeout: float = 20.0
    header: str = DEFAULT_HEADER
    build_code: Callable | None = None  # (rollout, proof) -> (code, proof offset); use common's
    outcome_advantage: Callable | None = None  # rewards array -> advantages array; use pvrl's
    std_eps: float = 1e-4


PRESETS = {
    "full": {},
    "no_truth": {"use_truth": False},
    "no_slim_check": {"use_slim_check": False},
    "no_necessity": {"use_necessity": False},
    "no_sufficiency": {"use_sufficiency": False},
    "refuted_body_leaf": {"refuted_body": "leaf"},
    "claim_first": {"plan_placement": "claim_first"},
    "leaf_outcome": {"mode": "leaf_outcome"},
    "block": {"mode": "block"},
    "pvrl_linear": {"mode": "pvrl_linear"},
}


def preset(name: str, **overrides) -> PlanCreditConfig:
    return replace(PlanCreditConfig(), **PRESETS[name], **overrides)


def needs_lean(cfg: PlanCreditConfig) -> bool:
    return cfg.mode == "plan" and (cfg.use_truth or cfg.use_sufficiency or
                                   (cfg.use_necessity and cfg.necessity_removal))
