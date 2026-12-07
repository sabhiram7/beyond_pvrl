"""Repair prompts built from a failed proof and its Lean messages, in three variants.

STP has no native error-feedback format (its repo only has the plain "Complete the following Lean 4
code" prompt), so feedback goes in as a Lean block comment, followed by the theorem again:
  first   the failed proof, then the first error (source line + message), then the statement again
  all     the same with up to four errors
  resume  DeepSeek-Prover-V1.5-style truncate-and-resume: the failed proof cut before the line of its
          first error that is not "unsolved goals", with no feedback text; the model continues it
Every variant ends exactly like the fresh prompt or a prefix-extension of it, so the code Lean checks
is header + statement + (kept prefix) + new completion.
"""
from __future__ import annotations

from common.code import PREFIX, cut_proof

MAX_MSG = 700
MAX_ERRORS = 4


def errors(msgs: list[dict]) -> list[dict]:
    return sorted((m for m in msgs if m["severity"] == "error"), key=lambda m: (m["line"], m["col"]))


def _describe(m: dict, code_lines: list[str]) -> str:
    src = code_lines[m["line"] - 1].strip() if 0 < m["line"] <= len(code_lines) else ""
    text = m["text"] if len(m["text"]) <= MAX_MSG else m["text"][:MAX_MSG] + " ..."
    return f"error at `{src}`:\n{text}"


def _feedback(parent: dict, errs: list[dict]) -> str:
    lines = parent["code"].splitlines()
    body = "\n\n".join(_describe(m, lines) for m in errs)
    return f"/- The proof above does not compile. Lean reports:\n\n{body}\n\nA corrected proof: -/\n\n"


def stmt_of(parent: dict) -> tuple[str, str]:
    from common.code import split_header
    return split_header(parent["code"][: parent["proof_offset"]])


def resume_prefix(parent: dict, msgs: list[dict]) -> str:
    proof = parent["code"][parent["proof_offset"]:]
    errs = [m for m in errors(msgs) if not m["text"].startswith("unsolved goals")]
    if not errs:
        return proof.rstrip() + "\n"
    start_line = parent["code"][: parent["proof_offset"]].count("\n") + 1
    keep = max(0, errs[0]["line"] - start_line)
    return "".join(proof.splitlines(keepends=True)[:keep])


def build(variant: str, parent: dict, msgs: list[dict]) -> tuple[str, str]:
    """(prompt text, proof prefix that is part of the checked code)."""
    header, stmt = stmt_of(parent)
    if variant == "resume":
        pre = resume_prefix(parent, msgs)
        return PREFIX + header + stmt + pre, pre
    errs = errors(msgs)[: 1 if variant == "first" else MAX_ERRORS]
    failed = cut_proof(parent["code"][parent["proof_offset"]:]).rstrip() + "\n\n"
    return PREFIX + header + stmt + failed + _feedback(parent, errs) + stmt, ""
