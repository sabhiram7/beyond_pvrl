"""Reads and writes LoRA adapter folders (adapter_config.json + adapter_model.safetensors) with numpy
only, so the soups can be built on vivi's CPU venv, which has no torch."""
from __future__ import annotations

import json
import os
import struct

import numpy as np

from plan.diagnostics.why_flat.adapter_norm import load_safetensors


def load_adapter(path: str) -> tuple[dict, dict]:
    with open(f"{path}/adapter_config.json") as f:
        cfg = json.load(f)
    return cfg, load_safetensors(f"{path}/adapter_model.safetensors")


def modules(weights: dict) -> list[str]:
    return sorted(k[: -len(".lora_A.weight")] for k in weights if k.endswith(".lora_A.weight"))


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even, the same rounding torch uses for float32 -> bfloat16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def save_safetensors(tensors: dict, path: str):
    header, blobs, off = {}, [], 0
    for name in sorted(tensors):
        buf = to_bf16(tensors[name]).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(tensors[name].shape), "data_offsets": [off, off + len(buf)]}
        blobs.append(buf)
        off += len(buf)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)


def save_adapter(path: str, cfg: dict, tensors: dict):
    os.makedirs(path, exist_ok=True)
    with open(f"{path}/adapter_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    save_safetensors(tensors, f"{path}/adapter_model.safetensors")
