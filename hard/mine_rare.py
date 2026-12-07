"""Collects every passing proof from a run's saved rollouts into one JSONL, one row per distinct (problem, proof),
with the problem's sample and pass counts so far. Reads pulled copies on vivi, so training is not touched; rewrites
the output atomically so readers never see a partial file.

    python -m hard.mine_rare --run /data3/.../rare_s1 --train train_rare.jsonl --out rare_mined/proofs.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os

from common.code import cut_proof
from common.data import load_jsonl


def mine(run: str) -> tuple[dict, dict]:
    counts = collections.defaultdict(lambda: [0, 0])
    proofs: dict = {}
    for p in sorted(glob.glob(f"{run}/rollouts/*.jsonl.gz")):
        step = int(os.path.basename(p).split("_")[1].split(".")[0])
        try:
            with gzip.open(p, "rt") as f:
                rows = [json.loads(x) for x in f]
        except (EOFError, OSError, json.JSONDecodeError):
            continue
        for r in rows:
            c = counts[r["problem_id"]]
            c[0] += 1
            if (r.get("verify") or {}).get("passed"):
                c[1] += 1
                proofs.setdefault((r["problem_id"], cut_proof(r["completion"])), step)
    return counts, proofs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = {r["id"]: r["prompt"] for r in load_jsonl(a.train)}
    counts, proofs = mine(a.run)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        for (pid, proof), step in sorted(proofs.items(), key=lambda x: (x[0][0], x[1])):
            n, c = counts[pid]
            f.write(json.dumps({"problem": pid, "prompt": prompts.get(pid), "proof": proof, "first_step": step,
                                "n_samples": n, "n_pass": c}, ensure_ascii=False) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(proofs)} distinct proofs on {len({p for p, _ in proofs})} problems from {sum(n for n, _ in counts.values())} samples")


if __name__ == "__main__":
    main()
