"""Draws the prompts to screen DeepSeek-Prover-V2 on, from the pools the STP hard set was built from: all of
train_hard, the train_10k prompts STP never solved or solved at 0.35-0.6, and Workbook prompts STP's screen left at
0 passes. Each row keeps its bucket so the yield can be read per source. Writes pool.jsonl and N shards for
common.eval_generate --fmt train.

    python -m hard.dsp_pool --hard train_hard.jsonl --train10k train_10k.jsonl --pooled pooled.jsonl \
        --screen screen.jsonl --verdicts verdicts.jsonl --out_dir out [--mid 600 --wb_zero 700 --shards 4]
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from common.code import split_prompt
from common.data import load_jsonl
from hard import sources
from hard.build_set import tally

KEYS = ("id", "prompt", "header", "source", "class", "bucket")


def stp_row(r: dict, bucket: str) -> dict:
    return {**r, "source": "stp_pooled", "class": sources.stmt_class(split_prompt(r["prompt"])[1]), "bucket": bucket,
            "header": r.get("header") or split_prompt(r["prompt"])[0]}


def buckets(a, rng) -> list[dict]:
    hard = [{**r, "bucket": "hard_" + ("stp" if r["source"] == "stp_pooled" else "other")} for r in load_jsonl(a.hard)]
    seen = {r["id"] for r in hard}
    pooled = {r["id"]: r for r in load_jsonl(a.pooled)}
    zero, mid = [], []
    for r in load_jsonl(a.train10k):
        p = pooled.get(r["id"])
        if p is None or r["id"] in seen:
            continue
        x = p["passes"] / p["n"]
        if x == 0:
            zero.append(stp_row(r, "stp_zero"))
        elif 0.35 < x <= 0.6:
            mid.append(stp_row(r, "stp_mid"))
    st = tally(load_jsonl(a.verdicts))
    wb = [{**r, "bucket": "wb_zero"} for r in load_jsonl(a.screen)
          if r["source"].startswith("lean_workbook") and r["id"] in st and st[r["id"]]["c"] == 0
          and not st[r["id"]]["stmt_err"] and r["id"] not in seen]
    pick = lambda xs, k: [xs[i] for i in sorted(rng.permutation(len(xs))[:k])]
    return hard + zero + pick(mid, a.mid) + pick(wb, a.wb_zero)


def main():
    ap = argparse.ArgumentParser()
    for k in ("hard", "train10k", "pooled", "screen", "verdicts", "out_dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--mid", type=int, default=600)
    ap.add_argument("--wb_zero", type=int, default=700)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = buckets(a, rng)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    with open(f"{a.out_dir}/pool.jsonl", "w") as f:
        f.writelines(json.dumps({k: r.get(k) for k in KEYS}, ensure_ascii=False) + "\n" for r in rows)
    for s in range(a.shards):
        with open(f"{a.out_dir}/pool_{s}.jsonl", "w") as f:
            f.writelines(json.dumps({"id": r["id"], "prompt": r["prompt"]}, ensure_ascii=False) + "\n"
                         for r in rows[s::a.shards])
    print(len(rows), dict(collections.Counter(r["bucket"] for r in rows)))


if __name__ == "__main__":
    main()
