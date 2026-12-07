"""All settings of one RL run. Defaults are PVRL's settings as stated in the paper; the configs override some."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


# Left out of the saved json at their defaults, so adding an option does not change existing runs' digests.
OPTIONAL_DEFAULTS = {"total_steps": None, "lr_schedule": "linear", "lr_tail": 0.1, "drop_uniform": False,
                     "init_adapter": "", "swap_gpu": False, "drop_zero": False}
# Paths and machine settings that do not change the training math, so a run may resume with other values
# (e.g. moved from an 80 GB card to a 32 GB one). Everything else must match the run's saved config.
RUNTIME_KEYS = frozenset({"max_steps", "run_dir", "model", "train_data", "lean_workers", "vllm_memory",
                          "adapter_dir", "micro_batch", "ckpt_every", "keep_adapter_every", "timeout_calib",
                          "swap_gpu"})


@dataclass
class TrainConfig:
    run_dir: str
    train_data: str = "/data/datasets/train_10k.jsonl"
    model: str = "/data/models/STP_model_Lean_0320"
    credit: str = "pvrl.credit:factory"
    credit_args: dict = field(default_factory=dict)
    seed: int = 0
    group_size: int = 4
    prompts_per_step: int = 24
    epochs: int = 1
    temperature: float = 0.9
    top_p: float = 1.0
    max_tokens: int = 1024
    max_model_len: int = 2048
    lean_timeout: float = 15.0
    tactics_mode: str = "same_call"
    beta: float = 0.04
    eps_low: float = 0.2
    eps_high: float = 0.28
    lr: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 64
    lora_alpha: int = 64
    lora_targets: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    micro_batch: int = 8
    vllm_memory: float = 0.40
    ckpt_every: int = 20
    keep_adapter_every: int = 50
    max_steps: int | None = None
    lean_workers: int | None = None
    adapter_dir: str = "/dev/shm/arl_adapters"
    timeout_calib: float | None = None
    total_steps: int | None = None  # overrides epochs * prompts-per-epoch; epochs then wrap around the set
    lr_schedule: str = "linear"  # linear | constant_tail
    lr_tail: float = 0.1  # constant_tail: share of the last steps with a cosine decay to 0
    drop_uniform: bool = False  # train only on groups with mixed outcomes
    drop_zero: bool = False  # instead: drop only groups whose every token advantage is zero (keeps all-fail groups)
    fork: dict = field(default_factory=dict)  # {"spec": "plan.fork:factory", **ForkConfig}; empty = off
    init_adapter: str = ""  # LoRA adapter to start from instead of a fresh one; a checkpoint still wins on resume
    swap_gpu: bool = False  # vLLM and the policy take turns on the GPU (common.gpu_swap), for cards under ~48 GB

    def to_json(self) -> str:
        d = asdict(self)
        for k, v in OPTIONAL_DEFAULTS.items():
            if d[k] == v:
                del d[k]
        return json.dumps(d, indent=1, sort_keys=True)

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]

    @classmethod
    def load(cls, path: str, **overrides) -> "TrainConfig":
        d = json.load(open(path))
        d.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**d)
