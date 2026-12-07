"""Prints a digest of everything old configs depend on: config json and digest of each shipped config, the linear
schedule, and the verifier and session defaults. Run under old and new code; the outputs must match.

    PYTHONPATH=<repo> python hard/tests/check_compat.py <repo>/common/configs
"""
from __future__ import annotations

import glob
import hashlib
import inspect
import json
import os
import sys
import types

for mod in ("torch", "torch.optim", "torch.optim.lr_scheduler"):
    sys.modules.setdefault(mod, types.ModuleType(mod))

from common.train_config import TrainConfig

out = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/*.json")):
    name = os.path.basename(f)
    if name == "grpo_hard.json":
        continue
    c = TrainConfig.load(f)
    out[name] = {"digest": c.digest(), "json": hashlib.sha256(c.to_json().encode()).hexdigest()}
total = 416
try:
    from common.lr_schedule import lr_factor
    sched = [lr_factor("linear", s, total) for s in range(total + 1)]
except ImportError:
    sched = [max(0.0, 1.0 - s / total) for s in range(total + 1)]
out["linear"] = hashlib.sha256(json.dumps(sched).encode()).hexdigest()
from common.verifier import Verifier
sig = inspect.signature(Verifier.__init__).parameters
out["verifier"] = [sig["recycle_after"].default, sig["max_uss_gb"].default]
from common.lean_session import Session
s = inspect.signature(Session.__init__).parameters
out["session"] = [s["max_envs"].default, s["recycle_after"].default, s["max_uss_gb"].default, s["max_rss_gb"].default]
print(json.dumps(out, indent=0, sort_keys=True))
