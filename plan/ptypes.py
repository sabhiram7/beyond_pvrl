"""Shared rollout and verifier types. Uses common/types.py when it exists, otherwise a local copy
that matches it field for field, so plan/ can be built and tested before common/."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

try:
    from common.types import Rollout, VerifyResult  # type: ignore
except ImportError:

    @dataclass
    class VerifyResult:
        passed: bool
        messages: list = field(default_factory=list)
        axioms: list = field(default_factory=list)
        timed_out: bool = False
        seconds: float = 0.0

    @dataclass
    class Rollout:
        problem_id: str
        theorem: str
        prompt: str
        completion: str
        token_ids: list = field(default_factory=list)
        token_offsets: list = field(default_factory=list)
        verify: VerifyResult | None = None


class Verifier(Protocol):
    def verify_many(self, codes: list[str], timeout: float) -> list[VerifyResult]: ...


def message_field(msg, name, default=None):
    if isinstance(msg, dict):
        return msg.get(name, default)
    return getattr(msg, name, default)
