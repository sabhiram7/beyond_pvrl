"""Trains a tiny random Llama on fixed rollouts with mixed advantages through common.train_on and prints a hash of the
weights, so old and new code can be compared with real gradients. Sampling noise in vLLM rules out comparing full runs.

    PYTHONPATH=<repo> python hard/tests/replay_train.py <scratch dir>
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common.policy import load_policy
from common.train_config import TrainConfig
from common.train_step import train_on
from common.types import Rollout

path = sys.argv[1]
torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                             max_position_embeddings=128, pad_token_id=0)).save_pretrained(path)
torch.manual_seed(1)
model = load_policy(path, 4, 4, ["q_proj", "v_proj"], None)
cfg = TrainConfig(run_dir="x", micro_batch=2, max_steps=3)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
total = 8
try:
    from common.lr_schedule import lr_factor
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(cfg.lr_schedule, s, total, cfg.lr_tail))
except ImportError:
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / total))
rng = np.random.default_rng(0)
rows, advs = [], []
for i in range(8):
    n = int(rng.integers(3, 9))
    rows.append(Rollout("p", "t", "x", "c", token_ids=rng.integers(1, 60, n).tolist(), prompt_token_ids=rng.integers(1, 60, 5).tolist(),
                        sample_logprobs=[]))
    advs.append(np.full(n, 1.5 if i % 4 == 0 else -0.5))
for _ in range(total):
    st = train_on(model, opt, sched, rows, advs, cfg, 0)
h = hashlib.sha256()
for p in params:
    h.update(p.detach().float().cpu().numpy().tobytes())
print("weights", h.hexdigest(), "grad_norm", st["grad_norm"], "lr", st["lr"])
