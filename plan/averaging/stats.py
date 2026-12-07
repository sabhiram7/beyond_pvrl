"""How similar the RL adapters' weight updates are, and whether a soup reproduces their average.
Pairwise cosine and Frobenius norms of dW = s * B @ A summed over all LoRA modules, computed through
the rank-r factors (<B1 A1, B2 A2> = sum((B1^T B2) * (A1 A2^T))) so no full matrix is formed.
--check compares a soup's update with scale x the mean update of its inputs, over all modules.

    python -m plan.averaging.stats ADAPTER_DIR [ADAPTER_DIR ...] [--check SOUP_DIR --scale S]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from plan.averaging.lora_io import load_adapter, modules
from plan.averaging.soup import lora_scale


def factors(path: str) -> dict:
    cfg, w = load_adapter(path)
    s = lora_scale(cfg)
    return {m: (s * w[f"{m}.lora_B.weight"], w[f"{m}.lora_A.weight"]) for m in modules(w)}


def inner(f1: dict, f2: dict) -> float:
    return float(sum(np.sum((b1.T @ b2) * (a1 @ a2.T)) for (b1, a1), (b2, a2) in
                     ((f1[m], f2[m]) for m in f1)))


def gram(fs: list[dict]) -> np.ndarray:
    n = len(fs)
    g = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            g[i, j] = g[j, i] = inner(fs[i], fs[j])
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters", nargs="+")
    ap.add_argument("--check")
    ap.add_argument("--scale", type=float, default=1.0, help="the soup's --scale")
    a = ap.parse_args()
    names = [os.path.basename(os.path.dirname(os.path.dirname(p.rstrip("/")))) or p for p in a.adapters]
    fs = [factors(p) for p in a.adapters]
    g = gram(fs)
    norm = np.sqrt(np.diag(g))
    cos = g / np.outer(norm, norm)
    mean_norm = float(np.sqrt(g.sum()) / len(fs))
    print(json.dumps({"names": names, "norm": norm.round(3).tolist(), "cos": cos.round(3).tolist(),
                      "norm_of_mean": round(mean_norm, 3)}))
    if a.check:
        sf = factors(a.check)
        c = a.scale / len(fs)
        cross = c * sum(inner(sf, f) for f in fs)
        own = inner(sf, sf)
        err = np.sqrt(max(own - 2 * cross + c * c * g.sum(), 0.0))
        print(json.dumps({"soup_norm": round(float(np.sqrt(own)), 4), "rel_err_vs_target": float(err / (a.scale * mean_norm))}))


if __name__ == "__main__":
    main()
