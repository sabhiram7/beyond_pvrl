"""Lets vLLM and the policy share one small GPU (the 32 GB card) by taking turns: while vLLM samples, the
policy's weights wait in CPU memory; while the policy trains, vLLM sleeps (weights in CPU memory, KV cache
dropped). The optimizer state stays on the GPU. Turned on by swap_gpu in the config; the math is unchanged."""
from __future__ import annotations

import gc

import torch


def to_sampling(model, sampler):
    model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    sampler.wake()


def to_training(model, sampler):
    sampler.sleep()
    model.to("cuda")
