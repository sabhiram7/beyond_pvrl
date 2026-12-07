"""How far each LoRA adapter moved from the base model, step by step: Frobenius norm of B@A per module
type (and relative to the step-416 adapter), read straight from the safetensors files with numpy so it
runs on the laptop without torch.

    python -m plan.diagnostics.why_flat.adapter_norm --runs outputs/8x/runs
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import struct

import numpy as np

DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": None}


def load_safetensors(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            buf = f.read(e - s)
            if meta["dtype"] == "BF16":
                arr = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(buf, dtype=DTYPES[meta["dtype"]]).astype(np.float32)
            out[name] = arr.reshape(meta["shape"])
    return out


def deltas(path: str) -> dict:
    w = load_safetensors(path)
    out = {}
    for k in w:
        if "lora_A" in k:
            b = k.replace("lora_A", "lora_B")
            out[k.replace(".lora_A.weight", "")] = w[b] @ w[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/8x/runs")
    ap.add_argument("--arms", nargs="+", default=["grpo_s0", "pvrl_s0", "ours_s0", "randfork_s0"])
    a = ap.parse_args()
    for arm in a.arms:
        paths = sorted(glob.glob(f"{a.runs}/{arm}/adapters/step_*/adapter_model.safetensors"))
        if not paths:
            continue
        final = deltas(paths[-1])
        f_norm = np.sqrt(sum(float((v ** 2).sum()) for v in final.values()))
        print(f"== {arm}: {len(paths)} adapters, |dW| at {os.path.basename(os.path.dirname(paths[-1]))} = {f_norm:.3f} "
              f"(alpha/r = 1; modules {len(final)})")
        prev = None
        for p in paths:
            d = deltas(p)
            tot = np.sqrt(sum(float((v ** 2).sum()) for v in d.values()))
            cos = sum(float((d[k] * final[k]).sum()) for k in d) / (tot * f_norm + 1e-12)
            step_move = np.sqrt(sum(float(((d[k] - prev[k]) ** 2).sum()) for k in d)) if prev else float("nan")
            by_type = collections.defaultdict(float)
            for k, v in d.items():
                by_type[k.split(".")[-1]] += float((v ** 2).sum())
            print(f"  {os.path.basename(os.path.dirname(p))}: |dW| {tot:.3f}  cos(final) {cos:.3f}  |dW - prev| {step_move:.3f}  "
                  + " ".join(f"{t}={np.sqrt(v):.2f}" for t, v in sorted(by_type.items())))
            prev = d


if __name__ == "__main__":
    main()
