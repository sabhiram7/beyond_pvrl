"""DeepSeek-Prover-V2 non-CoT prompt and proof extraction. The model answers with the whole theorem in a
lean4 block; we keep only the proof body after the target theorem's `:=` and re-attach our own statement,
so a restated or edited statement cannot pass."""
from __future__ import annotations

import re

USER = "Complete the following Lean 4 code:\n\n```lean4\n{}\n```"


def user_message(header: str, stmt: str) -> str:
    s = stmt.rstrip()
    s = s + "\n  sorry" if s.endswith("by") else s + " by\n  sorry"
    return USER.format((header + s).strip())


def answer_lead(stmt: str) -> str:
    """How the model's answer opens: a lean4 block restating the statement (without the header) up to `:= by`."""
    s = stmt.rstrip()
    return "```lean4\n" + (s if s.endswith("by") else s + " by")


def last_block(text: str) -> str | None:
    blocks = re.findall(r"```lean4?\n(.*?)(?:```|$)", text, re.S)
    return blocks[-1] if blocks else None


def extract_proof(text: str, name: str, stmt: str) -> str:
    """Proof text to append to stmt (which ends in `:= by`, `:= by\\n` or `:=`); a never-passing stub when not found."""
    block = last_block(text)
    m = block and re.search(r"\b(?:theorem|lemma|def|abbrev|instance)\s+" + re.escape(name) + r"\b", block)
    if not m:
        return "\n  sorry"
    rest = block[m.end():]
    k = re.search(r":=\s*by\b", rest)
    if not k:
        return "\n  sorry"
    body = rest[k.end():]
    if not stmt.rstrip().endswith("by"):
        return " by" + body
    # stmt + body must read as the model wrote it: drop the body's newline only when stmt already ends in one.
    return body[1:] if stmt.endswith("\n") and body.startswith("\n") else body
