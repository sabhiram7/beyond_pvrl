"""Save and resume a run: LoRA adapter, optimizer, scheduler, RNG and step, written atomically."""
from __future__ import annotations

import os
import shutil

import torch


def save(run_dir: str, step: int, model, opt, sched, keep_last: int = 2):
    tmp, final = f"{run_dir}/ckpt/.tmp_{step}", f"{run_dir}/ckpt/step_{step:05d}"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, f"{tmp}/trainer_state.pt")
    shutil.rmtree(final, ignore_errors=True)
    os.rename(tmp, final)
    for old in sorted(list_ckpts(run_dir))[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)


def list_ckpts(run_dir: str) -> list[str]:
    d = f"{run_dir}/ckpt"
    return sorted(f"{d}/{x}" for x in os.listdir(d) if x.startswith("step_")) if os.path.isdir(d) else []


def latest(run_dir: str) -> str | None:
    cks = list_ckpts(run_dir)
    return cks[-1] if cks else None


def restore(path: str, opt, sched) -> int:
    st = torch.load(f"{path}/trainer_state.pt", weights_only=False)
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    torch.set_rng_state(st["rng"])
    torch.cuda.set_rng_state(st["cuda_rng"])
    return int(st["step"])


def export_adapter(model, path: str):
    """Adapter for vLLM: written to a fresh directory so vLLM never reads a half-written file."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)
