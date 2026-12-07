"""Reads the output of `#print axioms` from Lean messages and checks it against the whitelist."""
import re

DEPENDS_RE = re.compile(r"depends on axioms: \[(.*?)\]", re.S)
NONE_RE = re.compile(r"does not depend on any axioms")


def axioms_from_text(text):
    m = DEPENDS_RE.search(text)
    if m:
        return frozenset(a.strip() for a in m.group(1).split(",") if a.strip())
    if NONE_RE.search(text):
        return frozenset()
    return None


def axioms_at_line(messages, line):
    for msg in messages:
        if msg["severity"] == "info" and msg["line"] == line:
            found = axioms_from_text(msg["data"])
            if found is not None:
                return found
    return None


def nonstandard(found, allowed):
    return sorted(found - allowed)
