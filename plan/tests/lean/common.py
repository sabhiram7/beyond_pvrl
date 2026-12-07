"""Shared fixtures for the Lean tests: the verifier from PLAN_VERIFIER and helpers that compile a
proof and wrap it as a rollout with its real full-compile result."""
import os

from plan.config import PlanCreditConfig
from plan.tests.helpers import char_tokens
from plan.ptypes import Rollout


def config() -> PlanCreditConfig:
    path = os.environ.get("PLAN_LEAN_HEADER_FILE")
    return PlanCreditConfig(header=open(path).read()) if path else PlanCreditConfig()


def compile_proof(verifier, theorem: str, proof: str, timeout: float = 60.0):
    cfg = config()
    return verifier.verify_many([cfg.header + theorem + proof], timeout)[0]


def real_rollout(verifier, theorem: str, proof: str) -> Rollout:
    vr = compile_proof(verifier, theorem, proof)
    ids, offs = char_tokens(proof)
    return Rollout("t", theorem, "", proof, ids, offs, vr)


def errors(vr):
    return [m for m in vr.messages if str(m["severity"] if isinstance(m, dict) else m.severity) == "error"]


def texts(vr, severity=None):
    out = []
    for m in vr.messages:
        sev = m["severity"] if isinstance(m, dict) else m.severity
        if severity is None or sev == severity:
            out.append(m["text"] if isinstance(m, dict) else m.text)
    return out
