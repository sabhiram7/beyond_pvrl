"""Rollout and verification records shared by the trainer, the credit functions and eval.

Positions in VerifyResult are relative to the exact code string that was verified: Lean's 1-based
line and 0-based codepoint column in `messages`, and codepoint offsets in `tactics`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class VerifyResult:
    passed: bool
    messages: list = field(default_factory=list)
    axioms: list = field(default_factory=list)
    timed_out: bool = False
    seconds: float = 0.0
    pass_lax: bool = False
    tactics: list = field(default_factory=list)
    crashed: bool = False
    banned: list = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VerifyResult":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Rollout:
    problem_id: str
    theorem: str
    prompt: str
    completion: str
    token_ids: list = field(default_factory=list)
    token_offsets: list = field(default_factory=list)
    verify: VerifyResult | None = None
    header: str = ""
    prompt_token_ids: list = field(default_factory=list)
    truncated: bool = False
    sample_logprobs: list = field(default_factory=list)
    code: str = ""
    proof_offset: int = 0
    given_tokens: int = 0  # leading tokens supplied as a fork prefix: excluded from the loss
    parent: int | None = None  # index of the fork's parent in its group

    @property
    def proof(self) -> str:
        from common.code import cut_proof
        return cut_proof(self.completion)
