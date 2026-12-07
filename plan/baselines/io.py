"""Reading a model's eval samples and verdicts, and writing baseline rows in the format
common/launch/collect_results.py reads: <eval>/<name>_<ds>.jsonl.gz records plus a verify_<name>.jsonl
verdict cache."""
from __future__ import annotations

import glob
import gzip
import json
import os
from collections import defaultdict

DATASETS = {"minif2f": 244, "proofnet": 186}


def read(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def append(path: str, rows: list[dict]) -> None:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "at") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write(path: str, rows: list[dict]) -> None:
    tmp = path + ".tmp" + (".gz" if path.endswith(".gz") else "")
    if os.path.exists(tmp):
        os.remove(tmp)
    append(tmp, rows)
    os.replace(tmp, path)


def verdicts(eval_dir: str) -> dict[str, dict]:
    """code -> verdict row, merged over every verify_*.jsonl in the eval dir."""
    out = {}
    for p in sorted(glob.glob(f"{eval_dir}/verify_*.jsonl")):
        out.update({r["code"]: r for r in read(p)})
    return out


def by_problem(samples: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for s in samples:
        out[s["problem_id"]].append(s)
    return {p: sorted(ss, key=lambda s: s["k"]) for p, ss in out.items()}


def cached(path: str) -> dict[str, dict]:
    return {r["code"]: r for r in read(path)} if os.path.exists(path) else {}


def verify_into(verifier, path: str, items: list[tuple[str, int]], timeout: float, keep_messages: bool,
                all_tactics: bool = False, chunk: int = 4000) -> dict[str, dict]:
    """Verifies (code, proof_offset) pairs not yet in the cache at `path`; returns the whole cache."""
    done = cached(path)
    todo = list(dict.fromkeys((c, o) for c, o in items if c not in done))
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        res = verifier.verify_many([c for c, _ in part], timeout, all_tactics=all_tactics,
                                   proof_offsets=[o for _, o in part])
        rows = []
        for (c, _), v in zip(part, res):
            r = {"code": c, "passed": v.passed, "pass_lax": v.pass_lax, "timed_out": v.timed_out,
                 "crashed": v.crashed, "seconds": v.seconds, "reason": v.reason, "banned": v.banned}
            if keep_messages:
                r.update(messages=v.messages, tactics=v.tactics, axioms=v.axioms)
            rows.append(r)
            done[c] = r
        append(path, rows)
        print(f"verified {min(i + chunk, len(todo))}/{len(todo)} -> {os.path.basename(path)}", flush=True)
    return done
