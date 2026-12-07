"""Text plumbing around Lean code: prompt and header splitting, building the code to verify, the
banlist, theorem names, and converting Lean (line, column) positions to string offsets."""
from __future__ import annotations

import re

PREFIX = "Complete the following Lean 4 code:\n\n```lean4\n"
FENCE = "```"
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_HEADER_LINE = re.compile(r"^(import\s|(?:open|set_option)\s(?!.*\sin\s*$)|--|\s*$)")
_NAME = re.compile(r"^\s*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma|def|abbrev|instance)\s+([^\s:({\[]+)", re.M)

BANNED = {
    "sorry": r"\bsorry\b",
    "admit": r"\badmit\b",
    "apply?": r"\bapply\?",
    "exact?": r"\bexact\?",
    "rw?": r"\brw\?",
    "native_decide": r"\bnative_decide\b",
    "#exit": r"#exit\b",
    "#eval": r"#eval\b",
    "run_tac": r"\brun_tac\b",
    "run_cmd": r"\brun_cmd\b",
    "axiom": r"\baxiom\b",
    "unsafe": r"\bunsafe\b",
    "implemented_by": r"\bimplemented_by\b",
    "extern": r"@\[\s*extern",
    "debug": r"\bdebug\.",
    "set_option": r"\bset_option\s+(?!maxHeartbeats\b|maxRecDepth\b)",
    "toplevel": r"(?m)^(theorem|lemma|def|instance|axiom|macro|syntax|elab|notation|infix|prefix|postfix|"
                r"attribute|open|namespace|section|end|example|abbrev|structure|class|inductive)\b",
}
_BANNED_RE = {k: re.compile(v) for k, v in BANNED.items()}


def cut_proof(completion: str) -> str:
    """The part of a completion Lean sees: everything before the first code fence."""
    k = completion.find(FENCE)
    return completion if k < 0 else completion[:k]


def split_header(text: str) -> tuple[str, str]:
    """Leading import/open/set_option/blank/comment lines form the header; the rest is the body."""
    pos = 0
    for line in text.splitlines(keepends=True):
        if not _HEADER_LINE.match(line):
            break
        pos += len(line)
    return text[:pos], text[pos:]


def split_prompt(prompt: str) -> tuple[str, str]:
    """(header, statement) of a prompt in the 'Complete the following Lean 4 code' format."""
    body = prompt[len(PREFIX):] if prompt.startswith(PREFIX) else prompt
    return split_header(body)


def build_code(rollout, proof: str) -> tuple[str, int]:
    """Code to verify for this rollout with the given proof text, and where the proof starts in it."""
    header = rollout.header
    if not header and rollout.prompt:
        header = split_prompt(rollout.prompt)[0]
    prefix = header + rollout.theorem
    return prefix + proof, len(prefix)


def theorem_name(statement: str) -> str | None:
    m = _NAME.search(statement)
    return m.group(1) if m else None


def strip_comments(text: str) -> str:
    """Blanks out `--` line comments and nested `/- -/` block comments, keeping offsets."""
    out, i, depth, n = list(text), 0, 0, len(text)
    while i < n:
        if text.startswith("/-", i):
            depth += 1
            out[i] = out[i + 1] = " "
            i += 2
        elif depth and text.startswith("-/", i):
            depth -= 1
            out[i] = out[i + 1] = " "
            i += 2
        elif depth:
            if text[i] != "\n":
                out[i] = " "
            i += 1
        elif text.startswith("--", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        else:
            i += 1
    return "".join(out)


def banned_hits(proof: str) -> list[tuple[str, int]]:
    """(rule name, offset) for every banned construct in the proof, comments ignored."""
    clean = strip_comments(proof)
    hits = [(name, m.start()) for name, rx in _BANNED_RE.items() for m in rx.finditer(clean)]
    return sorted(hits, key=lambda h: h[1])


def line_starts(code: str) -> list[int]:
    starts = [0]
    starts.extend(i + 1 for i, c in enumerate(code) if c == "\n")
    return starts


def offset_of(starts: list[int], line: int, col: int) -> int:
    """Lean lines are 1-based, columns 0-based codepoints."""
    line = max(1, min(int(line), len(starts)))
    return starts[line - 1] + int(col)
