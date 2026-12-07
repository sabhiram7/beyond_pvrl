"""Training prompts for the opener arm: problems the rare arm solved at most 5% of the time (from the mined
proofs file, which only lists problems with at least one pass), then hard-set prompts with the lowest pooled
rates until there are n. Only rows of the hard set are used, so its leakage filtering carries over.

    python -m hard.opener_set --mined rare_mined/proofs.jsonl --hard train_hard.jsonl --n 600 --out train_opener.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

from common.data import load_jsonl


def mined_rates(rows) -> dict[str, float]:
    return {r["problem"]: r["n_pass"] / r["n_samples"] for r in rows if r["n_samples"]}


def pick(hard: list[dict], rates: dict[str, float], max_rate: float, n: int) -> tuple[list[dict], list[dict]]:
    by_id = {r["id"]: r for r in hard}
    rare = [{**by_id[p], "opener_src": "mined", "mined_rate": q}
            for p, q in sorted(rates.items(), key=lambda x: (x[1], x[0])) if q <= max_rate and p in by_id]
    taken = {r["id"] for r in rare}
    rest = sorted((r for r in hard if r["id"] not in taken and r.get("rate") is not None), key=lambda r: (r["rate"], r["id"]))
    fill = [{**r, "opener_src": "fill"} for r in rest[:max(0, n - len(rare))]]
    return rare, fill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mined", required=True)
    ap.add_argument("--hard", required=True)
    ap.add_argument("--max_rate", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rates = mined_rates(load_jsonl(a.mined)) if os.path.exists(a.mined) else {}
    rare, fill = pick(load_jsonl(a.hard), rates, a.max_rate, a.n)
    with open(a.out + ".tmp", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rare + fill)
    os.replace(a.out + ".tmp", a.out)
    print(f"mined {len(rare)} (rate <= {a.max_rate} of {len(rates)} mined problems), fill {len(fill)} "
          f"(pooled rate {fill[0]['rate'] if fill else '-'}..{fill[-1]['rate'] if fill else '-'}) -> {a.out}")


if __name__ == "__main__":
    main()
