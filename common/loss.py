"""The group-relative policy loss (PVRL's objective) with per-token advantages, written to match TRL's `_compute_loss` term by term:
clipped ratio with (eps_low, eps_high), k3 KL to the reference added per token with weight beta, and
token-level aggregation ("dapo": sum over every completion token of the step / their total count).
Log-probs come from temperature-scaled logits, as TRL does."""
from __future__ import annotations

import torch


def token_logprobs(logits: torch.Tensor, ids: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-prob of `ids` and entropy, computed in fp32 one row at a time to bound memory."""
    lps, ents = [], []
    for row_logits, row_ids in zip(logits, ids):
        lsm = torch.log_softmax(row_logits.float() / temperature, dim=-1)
        lps.append(lsm.gather(-1, row_ids.unsqueeze(-1)).squeeze(-1))
        with torch.no_grad():
            ents.append(-(lsm.exp() * lsm).sum(-1))
    return torch.stack(lps), torch.stack(ents)


def policy_loss(logp, old_logp, ref_logp, adv, mask, beta: float, eps_low: float, eps_high: float,
                n_tokens_total: float) -> tuple[torch.Tensor, dict]:
    """Loss contribution of one micro-batch; summing over the step's micro-batches gives the token mean."""
    ratio = torch.exp(logp - old_logp)
    clipped = torch.clamp(ratio, 1 - eps_low, 1 + eps_high)
    per_tok = -torch.min(ratio * adv, clipped * adv)
    kl = torch.zeros_like(logp)
    if beta != 0.0:
        kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1
        per_tok = per_tok + beta * kl
    loss = (per_tok * mask).sum() / n_tokens_total
    with torch.no_grad():
        m = mask.bool()
        clip_frac = ((ratio < 1 - eps_low) & (adv < 0)) | ((ratio > 1 + eps_high) & (adv > 0))
        stats = {"kl_sum": float((kl * mask).sum()), "clip_sum": float((clip_frac & m).sum()),
                 "tokens": float(mask.sum())}
    return loss, stats
