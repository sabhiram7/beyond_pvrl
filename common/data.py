"""Training prompts (10k from STP_Lean_0320) and eval problems (DeepSeek-Prover-V1.5's MiniF2F and
ProofNet jsonl), as dicts {id, prompt, ...}. Eval prompt formats: E1 = PVRL Table 6 on the DS files
(header + formal_statement, no informal prefix), E1nonl = E1 without the trailing newline, E2 = STP's
own prompt (fixed header + statement up to `sorry`)."""
from __future__ import annotations

import json
import re

from common.code import PREFIX, split_prompt, theorem_name

STP_HEADER = "import Mathlib\nimport Aesop\nset_option maxHeartbeats 0\nopen BigOperators Real Nat Topology Rat\n"


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def eval_problems(path: str, split: str, fmt: str = "E1") -> list[dict]:
    """DS jsonl rows of one split as problems with a prompt in the given format."""
    out = []
    for row in load_jsonl(path):
        if row["split"] != split:
            continue
        stmt = row["formal_statement"]
        if fmt == "E1":
            prompt = PREFIX + row["header"] + stmt
        elif fmt == "E1nonl":
            prompt = PREFIX + row["header"] + stmt.rstrip("\n")
        elif fmt == "E2":
            prompt = PREFIX + STP_HEADER + "\n" + stmt.rsplit("sorry", 1)[0].strip()
        else:
            raise ValueError(fmt)
        out.append({"id": row["name"], "prompt": prompt, "header": row["header"]})
    return out


def signature(stmt: str) -> str:
    """Binders and goal of a theorem statement, whitespace-normalised, without keyword and name."""
    head = stmt.split(":=", 1)[0]
    parts = re.split(r"\s+", head.strip(), maxsplit=2)
    return re.sub(r"\s+", " ", parts[2] if len(parts) > 2 else "").strip()


def alpha_signature(stmt: str) -> str:
    """Signature with short variable names (≤ 3 chars, no dots) renamed in order of appearance."""
    names: dict[str, str] = {}
    return re.sub(r"(?<![\w.])[A-Za-z_][A-Za-z0-9_']{0,2}(?:[₀-₉]*)(?![\w.])",
                  lambda m: names.setdefault(m.group(0), f"v{len(names)}"), signature(stmt))


def contamination_keys(statements: list[str]) -> tuple[set, set, set]:
    return ({theorem_name(s) for s in statements}, {signature(s) for s in statements},
            {alpha_signature(s) for s in statements})


def is_contaminated(statement: str, keys: tuple[set, set, set]) -> bool:
    names, sigs, alphas = keys
    return theorem_name(statement) in names or signature(statement) in sigs or alpha_signature(statement) in alphas
