"""The strategy menu for strategy-conditioned GRPO: what text each hint puts after `:= by\\n`. Built-in variants
are (opener, style) pairs from the opener test's list. A menu file, when given and present, replaces them; it may be
a list of entries, {"strategies": [...]}, or {name: text}. An entry has a name and a comment text (`text`,
`comment` or `plan`), or a tactic (`prefix`/`tactic`) for a prefix hint. A comment without a leading `--` is
written as `-- Strategy: <text>`, as in the opener test."""
from __future__ import annotations

import json
import os

from plan.diagnostics.opener_test.openers import prefill

DEFAULT_VARIANTS = [["by_contra", "prefix"], ["interval_cases", "comment"], ["have_bound", "comment"],
                    ["by_contra", "comment"]]


def comment_line(text: str) -> str:
    t = text.strip()
    return f"  {t}\n" if t.startswith("--") else f"  -- Strategy: {t}\n"


def entry_prefill(e: dict) -> tuple[str, str]:
    for k in ("prefix", "tactic"):
        if e.get(k):
            return f"{e['name']}/prefix", "  " + e[k].strip()
    for k in ("text", "comment", "plan"):
        if e.get(k):
            return f"{e['name']}/comment", comment_line(e[k])
    raise ValueError(f"menu entry without text: {e}")


def load_menu(path: str) -> dict[str, str]:
    d = json.load(open(path))
    if isinstance(d, dict) and "strategies" in d:
        d = d["strategies"]
    if isinstance(d, dict):
        d = [{"name": k, "text": v} if isinstance(v, str) else {"name": k, **v} for k, v in d.items()]
    return dict(entry_prefill(e) for e in d)


def variant_prefills(variants, menu: str = "") -> dict[str, str]:
    """{hint key: text after `:= by\\n`}; the menu file wins when it exists."""
    if menu and os.path.exists(menu):
        return load_menu(menu)
    return {f"{o}/{s}": prefill(o, s) for o, s in variants}
