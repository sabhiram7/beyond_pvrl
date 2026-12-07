"""Small jsonl helpers shared by the repair pilot scripts."""
from __future__ import annotations

import gzip
import json


def read(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(path: str, rows) -> int:
    opener = gzip.open if path.endswith(".gz") else open
    n = 0
    with opener(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
