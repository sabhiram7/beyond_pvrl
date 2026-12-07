"""Reads the gate's inputs: the 2,000 STP samples and the per-sample gate rows (same order)."""
from __future__ import annotations

import gzip
import json


def read_jsonl(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def result_dict(vr) -> dict:
    return {"passed": vr.passed, "pass_lax": vr.pass_lax, "timed_out": vr.timed_out, "crashed": vr.crashed,
            "seconds": vr.seconds, "reason": vr.reason, "messages": vr.messages, "tactics": vr.tactics}


def errors_of(res: dict) -> list[str]:
    return [m["text"] for m in res["messages"] if m["severity"] == "error"]
