"""Builds the weight-space average of several LoRA adapters as one LoRA that is exact: stacking the A
matrices and the weighted B matrices gives sum_i w_i B_i A_i. Averaging A and B separately would not
(it adds cross terms). Rank of the result is the sum of the ranks, so serve it with --lora_rank >= that.
--scale < 1 shrinks the averaged update toward the base model (WiSE-FT interpolation, alpha = scale).

    python -m plan.averaging.soup --out DIR [--scale 0.5] ADAPTER_DIR [ADAPTER_DIR ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from plan.averaging.lora_io import load_adapter, modules, save_adapter


def lora_scale(cfg: dict) -> float:
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("only plain LoRA with one rank and alpha is supported")
    return cfg["lora_alpha"] / cfg["r"]


def soup(adapters: list[tuple[dict, dict]], scale: float) -> tuple[dict, dict]:
    mods = modules(adapters[0][1])
    if any(modules(w) != mods for _, w in adapters):
        raise ValueError("adapters target different modules")
    ws = [scale / len(adapters) * lora_scale(c) for c, _ in adapters]
    out = {}
    for m in mods:
        out[f"{m}.lora_A.weight"] = np.concatenate([w[f"{m}.lora_A.weight"] for _, w in adapters], axis=0)
        out[f"{m}.lora_B.weight"] = np.concatenate([wi * w[f"{m}.lora_B.weight"] for wi, (_, w) in zip(ws, adapters)], axis=1)
    rank = sum(c["r"] for c, _ in adapters)
    cfg = {**adapters[0][0], "r": rank, "lora_alpha": rank}
    return cfg, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    cfg, w = soup([load_adapter(p) for p in a.adapters], a.scale)
    save_adapter(a.out, cfg, w)
    with open(f"{a.out}/soup.json", "w") as f:
        json.dump({"adapters": a.adapters, "scale": a.scale, "rank": cfg["r"]}, f, indent=2)
    print(f"wrote rank-{cfg['r']} soup of {len(a.adapters)} adapters (scale {a.scale}) to {a.out}")


if __name__ == "__main__":
    main()
