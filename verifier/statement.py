"""Small text helpers: find the theorem name and compare statements ignoring whitespace."""
import re

NAME_RE = re.compile(r"^\s*(?:theorem|lemma)\s+([^\s:({\[]+)", re.M)


def theorem_name(statement):
    m = NAME_RE.search(statement)
    return m.group(1) if m else None


def squash(text):
    return re.sub(r"\s+", "", text)


def starts_with_statement(code, statement):
    return squash(code).startswith(squash(statement))
