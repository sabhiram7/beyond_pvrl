"""How the STP base model is prompted and where the proof sits in its answer: the training prompt goes in as raw
text, and the proof is the completion up to the first code fence."""
from __future__ import annotations

from common.code import cut_proof


def prompt_ids(tok, prompt: str) -> list[int]:
    """Token ids for a prompt in the 'Complete the following Lean 4 code' format."""
    return tok(prompt).input_ids


def proof_text(completion: str) -> str:
    """The text appended to header + statement to form the code Lean checks."""
    return cut_proof(completion)
