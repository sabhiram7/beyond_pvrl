"""One optimizer step's training pass: length-sorted micro-batches, policy and reference log-probs,
the policy loss with per-token advantages, gradient clipping and the update. Returns step statistics."""
from __future__ import annotations

import numpy as np
import torch

from common.loss import policy_loss
from common.policy import completion_logprobs, make_batch, reference_logprobs


def pad(rows: list, C: int, value: float = 0.0) -> torch.Tensor:
    return torch.tensor([list(r) + [value] * (C - len(r)) for r in rows], device="cuda", dtype=torch.float32)


def probe_memory(model, cfg, pad_id: int, prompt_len: int = 512):
    """Forward/backward at the largest shape a step can produce, so an OOM shows at startup, not hours in."""
    ids = [[pad_id + 1] * prompt_len] * cfg.micro_batch
    comp = [[pad_id + 1] * cfg.max_tokens] * cfg.micro_batch
    batch = make_batch(ids, comp, pad_id)
    model.train()
    if cfg.beta:
        reference_logprobs(model, batch, cfg.temperature)
    logp, _ = completion_logprobs(model, batch, cfg.temperature)
    (logp.sum() * 0.0).backward()
    model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    torch.cuda.empty_cache()
    return peak


def mask_given(mask: torch.Tensor, rollouts) -> torch.Tensor:
    """Zeroes the loss mask over each fork's given prefix, in place; a no-op when no rollout is a fork."""
    for i, r in enumerate(rollouts):
        if r.given_tokens:
            mask[i, :r.given_tokens] = 0.0
    return mask


def train_on(model, opt, sched, rollouts, advantages, cfg, pad_id: int) -> dict:
    items = sorted(zip(rollouts, advantages), key=lambda x: len(x[0].prompt_token_ids) + len(x[0].token_ids))
    n_tok = float(sum(len(r.token_ids) - r.given_tokens for r, _ in items))
    sums = {"kl_sum": 0.0, "clip_sum": 0.0, "tokens": 0.0, "loss": 0.0, "ent_sum": 0.0, "gap_sum": 0.0,
            "gap_tokens": 0.0}
    model.train()
    for k in range(0, len(items), cfg.micro_batch):
        mb = items[k:k + cfg.micro_batch]
        batch = make_batch([r.prompt_token_ids for r, _ in mb], [r.token_ids for r, _ in mb], pad_id)
        mask, C = batch[4], batch[6]
        mask_given(mask, [r for r, _ in mb])
        ref = reference_logprobs(model, batch, cfg.temperature) if cfg.beta else None
        logp, ent = completion_logprobs(model, batch, cfg.temperature)
        adv = pad([a for _, a in mb], C)
        loss, st = policy_loss(logp, logp.detach(), ref, adv, mask, cfg.beta, cfg.eps_low, cfg.eps_high, n_tok)
        loss.backward()
        for key in ("kl_sum", "clip_sum", "tokens"):
            sums[key] += st[key]
        sums["loss"] += float(loss.detach())
        sums["ent_sum"] += float((ent * mask).sum())
        lp_rows = [r.sample_logprobs for r, _ in mb]
        if all(len(x) == len(r.token_ids) for x, (r, _) in zip(lp_rows, mb)):
            vl = pad(lp_rows, C)
            sums["gap_sum"] += float(((logp.detach() - vl).abs() * mask).sum())
            sums["gap_tokens"] += float(mask.sum())
    params = [p for p in model.parameters() if p.requires_grad]
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    t = max(sums["tokens"], 1.0)
    return {"loss": sums["loss"], "kl": sums["kl_sum"] / t, "clip_frac": sums["clip_sum"] / t,
            "entropy": sums["ent_sum"] / t, "grad_norm": gnorm, "lr": sched.get_last_lr()[0],
            "logprob_gap": sums["gap_sum"] / max(sums["gap_tokens"], 1.0),
            "adv_abs_mean": float(np.mean([np.abs(a).mean() for _, a in items]))}
