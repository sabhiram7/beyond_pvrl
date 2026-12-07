"""The trainable policy: the base model in bf16 with a LoRA adapter (PEFT), and log-probs of sampled
completions under the policy and under the reference (the same model with the adapter disabled).

Batches put each prompt left-padded and each completion right-padded, with explicit position ids,
so RoPE positions match what vLLM used during sampling.
"""
from __future__ import annotations

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

from common.loss import token_logprobs


def load_policy(model_path: str, rank: int, alpha: int, targets: list[str], adapter_path: str | None = None):
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    base.config.use_cache = False
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets, bias="none",
                         task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def make_batch(prompts: list[list[int]], completions: list[list[int]], pad_id: int):
    """Left-padded prompts + right-padded completions; returns tensors and the completion mask."""
    P = max(len(p) for p in prompts)
    C = max(len(c) for c in completions)
    ids, attn, comp, cmask = [], [], [], []
    for p, c in zip(prompts, completions):
        ids.append([pad_id] * (P - len(p)) + p + c + [pad_id] * (C - len(c)))
        attn.append([0] * (P - len(p)) + [1] * (len(p) + len(c)) + [0] * (C - len(c)))
        comp.append(c + [pad_id] * (C - len(c)))
        cmask.append([1] * len(c) + [0] * (C - len(c)))
    t = lambda x: torch.tensor(x, device="cuda")
    attn_t = t(attn)
    pos = (attn_t.cumsum(-1) - 1).clamp(min=0)
    return t(ids), attn_t, pos, t(comp), t(cmask).float(), P, C


def completion_logprobs(model, batch, temperature: float):
    ids, attn, pos, comp, _, P, C = batch
    out = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=C + 1)
    logits = out.logits[:, :C]
    return token_logprobs(logits, comp, temperature)


@torch.no_grad()
def reference_logprobs(model, batch, temperature: float):
    with model.disable_adapter():
        return completion_logprobs(model, batch, temperature)[0]
