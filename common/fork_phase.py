"""The trainer's optional fork phase: after the group is verified and
credited, a forker picks (group, parent, prefix tokens), m continuations are sampled from the parent's
own prefix through the current adapter, verified, and turned into extra training rollouts whose given
prefix is masked out of the loss. With no forker configured the trainer never calls this."""
from __future__ import annotations

import time

from common.code import build_code, cut_proof
from common.tokens import text_and_offsets
from common.types import Rollout


def make_fork(parent: Rollout, n: int, sample, token_bytes) -> Rollout:
    ids = list(parent.token_ids[:n]) + list(sample.token_ids)
    text, offsets = text_and_offsets(ids, token_bytes)
    lps = list(parent.sample_logprobs[:n]) + list(sample.logprobs) if parent.sample_logprobs else []
    r = Rollout(parent.problem_id, parent.theorem, parent.prompt, text, ids, offsets, header=parent.header,
                prompt_token_ids=list(parent.prompt_token_ids), truncated=(sample.finish_reason == "length"),
                sample_logprobs=lps, given_tokens=n)
    r.code, r.proof_offset = build_code(r, cut_proof(text))
    return r


def fork_phase(forker, groups, advs, sampler, adapter, token_bytes, verifier, verify_fn, cfg, step: int, seed_fn,
               credit=None):
    """Returns (group advs with prefix values, fork rollouts, their advs, metrics). With the run's credit
    function given, each parent's m forks are credited by it as one group."""
    t0 = time.time()
    reqs = forker.requests(groups, verifier, step)
    t_cert = time.time()
    m = forker.cfg.m
    forks, fork_advs, by_group = [], [], {}
    if reqs:
        prompts = [groups[q.group][q.parent].prompt_token_ids + list(groups[q.group][q.parent].token_ids[:q.n_tokens])
                   for q in reqs]
        budgets = [max(1, cfg.max_tokens - q.n_tokens) for q in reqs]
        seeds = [seed_fn(cfg.seed, step, 100000 + q.group) for q in reqs]
        samples = sampler.generate(prompts, m, cfg.temperature, cfg.top_p, budgets, seeds, adapter)
        for q, ss in zip(reqs, samples):
            fs = [make_fork(groups[q.group][q.parent], q.n_tokens, s, token_bytes) for s in ss]
            for f in fs:
                f.parent = q.parent
            by_group.setdefault(q.group, {})[q.parent] = fs
        verify_fn(verifier, [f for d in by_group.values() for fs in d.values() for f in fs], cfg)
    t_gen = time.time()
    advs = list(advs)
    sibling_credit = (lambda fs: credit(fs, verifier)) if credit else None
    for g, d in sorted(by_group.items()):
        advs[g], fa = forker.advantages(groups[g], advs[g], d, sibling_credit)
        for k in sorted(d):
            forks.extend(d[k])
            fork_advs.extend(fa[k])
    rescued = [any(f.verify.passed for f in fs) for d in by_group.values() for fs in d.values()]
    dead = [g for g, grp in enumerate(groups) if not any(r.verify.passed for r in grp)]
    metrics = {"fork_groups": len(reqs) / max(1, len(groups)), "fork_rollouts": len(forks),
               "fork_rescue": sum(rescued) / max(1, len(rescued)),
               "fork_pass": sum(f.verify.passed for f in forks) / max(1, len(forks)),
               "fork_dead_groups_rescued": sum(any(f.verify.passed for fs in by_group.get(g, {}).values() for f in fs)
                                               for g in dead),
               "fork_given_frac": sum(f.given_tokens for f in forks) / max(1, sum(len(f.token_ids) for f in forks)),
               "t_fork_certify": t_cert - t0, "t_fork_gen_verify": t_gen - t_cert}
    return advs, forks, fork_advs, metrics
