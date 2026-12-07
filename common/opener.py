"""Opener exploration (off unless the config has an `opener` block): in each group of G, a fraction of the
rollouts start from a forced opener, a tactic prefix or a strategy comment from the opener test's list,
and the policy writes the rest. The other rollouts are sampled freely. Everything is verified and scored
as usual and the group advantage is plain GRPO over all G.

The opener tokens are part of the completion, so a forced success raises the chance the policy picks that
opener unprompted. They were not sampled from the policy, so they stay in the loss only where their
advantage is positive (common.train_step.mask_forced): a failure must not push down an opener the trainer
chose. No importance weight on them: the true one, pi(opener) / 1, would be tiny and cancel the signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from common.rollouts import make_rollout
from plan.diagnostics.opener_test.openers import OPENERS, prefill


@dataclass
class OpenerConfig:
    frac: float = 0.5
    style: str = "prefix"  # prefix | comment
    sampling: str = "uniform"  # uniform | success (weight = prior + forced passes so far)
    prior: float = 1.0
    names: list | None = None  # subset of OPENERS; None = all
    replay: str = ""  # mined proofs jsonl (common.replay); empty = off
    variants: list | None = None  # [[opener, style], ...] mixing styles (common.strategy_menu); overrides names/style
    menu: str = ""  # strategy menu json; replaces the variants once it exists, re-read at checkpoint steps
    train_hint: bool = True  # False: hint tokens never enter the loss (common.train_step.mask_forced)


def opener_text(name: str, style: str) -> str:
    """Training prompts end at `:= by`, the opener test's prefills start after `:= by\\n`."""
    return "\n" + prefill(name, style)


def hint_texts(cfg: OpenerConfig) -> dict[str, str]:
    """{hint key: text after `:= by`}, starting with the newline."""
    if cfg.variants or cfg.menu:
        from common.strategy_menu import DEFAULT_VARIANTS, variant_prefills
        return {k: "\n" + t for k, t in variant_prefills(cfg.variants or DEFAULT_VARIANTS, cfg.menu).items()}
    return {o: opener_text(o, cfg.style) for o in cfg.names or OPENERS}


def opener_token_ids(cfg: OpenerConfig, tok) -> dict[str, list[int]]:
    return {k: tok(t, add_special_tokens=False).input_ids for k, t in hint_texts(cfg).items()}


def dsp2_hint_ids(texts: dict[str, str], tok, batch) -> list[dict[str, list[int]]]:
    """Per prompt: DeepSeek-Prover-V2 restates the theorem before its proof, so a dsp2 hint is that restatement
    (common.dsp2_format.answer_lead) plus the hint, tokenized as one string and masked like any forced opener."""
    from common.code import split_prompt
    from common.dsp2_format import answer_lead
    leads = [answer_lead(split_prompt(p["prompt"])[1]) for p in batch]
    return [{k: tok(lead + t, add_special_tokens=False).input_ids for k, t in texts.items()} for lead in leads]


def weights(cfg: OpenerConfig, names: list[str], passes: dict[str, int]) -> np.ndarray:
    w = np.ones(len(names)) if cfg.sampling == "uniform" else \
        np.array([cfg.prior + passes.get(o, 0) for o in names], dtype=float)
    return w / w.sum()


def passes_so_far(history: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for h in history:
        for o, c in h.get("opener_passes", {}).items():
            out[o] = out.get(o, 0) + c
    return out


def assign(cfg: OpenerConfig, group_size: int, names: list[str], passes: dict, seed: int) -> list[str]:
    """Openers for the forced rollouts of one group, drawn i.i.d."""
    k = int(round(cfg.frac * group_size))
    rng = np.random.default_rng(seed)
    return [names[j] for j in rng.choice(len(names), size=k, p=weights(cfg, names, passes))]


def per_prompt(ids_of, n: int) -> list[dict]:
    """ids_of is one {hint: ids} for every prompt, or a list of them, one per prompt (dsp2_hint_ids)."""
    return ids_of if isinstance(ids_of, list) else [ids_of] * n


def plan_requests(prompt_ids, group_size, cfg, ids_of, passes, seed_fn, max_tokens, free_ids=None):
    """One sampler request per free block and per (prompt, opener): (prompt idx, opener or '', n, ids, budget, seed).
    free_ids, when given, are the prompts the free block samples from instead (common.ttrl)."""
    ids_of = per_prompt(ids_of, len(prompt_ids))
    reqs = []
    for i, p in enumerate(prompt_ids):
        hint = ids_of[i]
        forced = assign(cfg, group_size, list(hint), passes, seed_fn(i, 0))
        if group_size - len(forced):
            reqs.append((i, "", group_size - len(forced), free_ids[i] if free_ids else p, max_tokens, seed_fn(i, 1)))
        for j, o in enumerate(sorted(set(forced))):
            reqs.append((i, o, forced.count(o), p + hint[o], max(1, max_tokens - len(hint[o])), seed_fn(i, 2 + j)))
    return reqs


def forced_rollout(problem, prompt_ids, opener: str, opener_ids, sample, tb, fmt: str = "stp"):
    s = SimpleNamespace(token_ids=list(opener_ids) + list(sample.token_ids), finish_reason=sample.finish_reason,
                        logprobs=[0.0] * len(opener_ids) + list(sample.logprobs) if sample.logprobs else [])
    r = make_rollout(problem, prompt_ids, s, tb, fmt)
    r.forced_tokens, r.opener = len(opener_ids), opener
    return r


def sample_groups(sampler, batch, prompt_ids, cfg: OpenerConfig, ids_of, passes, seed_fn, tc, adapter, tb, free=None):
    """free: optional (problems, prompt ids) for the free rollouts, in batch order."""
    free_batch, free_ids = free or (batch, None)
    fmt = getattr(tc, "prompt_format", "stp")
    reqs = plan_requests(prompt_ids, tc.group_size, cfg, ids_of, passes, seed_fn, tc.max_tokens, free_ids)
    outs = sampler.generate([q[3] for q in reqs], [q[2] for q in reqs], tc.temperature, tc.top_p,
                            [q[4] for q in reqs], [q[5] for q in reqs], adapter)
    ids_of = per_prompt(ids_of, len(batch))
    groups = [[] for _ in batch]
    for (i, o, *_), ss in zip(reqs, outs):
        for s in ss:
            groups[i].append(forced_rollout(batch[i], prompt_ids[i], o, ids_of[i][o], s, tb, fmt) if o else
                             make_rollout(free_batch[i], free_ids[i] if free_ids else prompt_ids[i], s, tb, fmt))
    return groups


def opener_metrics(groups) -> dict:
    groups = [[r for r in g if r.opener != "replay"] for g in groups]
    flat = [r for g in groups for r in g]
    free = [r.verify.passed for r in flat if not r.opener]
    n, c = {}, {}
    for r in flat:
        if r.opener:
            n[r.opener] = n.get(r.opener, 0) + 1
            c[r.opener] = c.get(r.opener, 0) + int(r.verify.passed)
    forced = sum(n.values())
    return {"free_pass": float(np.mean(free)) if free else 0.0,
            "forced_pass": sum(c.values()) / forced if forced else 0.0,
            "opener_pass": {o: c[o] / n[o] for o in sorted(n)}, "opener_n": dict(sorted(n.items())),
            "opener_passes": dict(sorted(c.items())),
            "groups_free_dead_forced_pass": sum(not any(r.verify.passed for r in g if not r.opener) and
                                                any(r.verify.passed for r in g if r.opener) for g in groups)}
