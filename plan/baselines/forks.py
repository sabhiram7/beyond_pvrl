"""The fork steps of fork-at-inference: certify failed proofs (sorry-skeleton closes the goal, using the
same candidate order and checks as training's plan.fork), turn certified parents into continuation
jobs (round-robin call allocation), and generate the continuations with vLLM."""
from __future__ import annotations

import re
import zlib

import numpy as np

from common.code import cut_proof
from plan.config import preset
from plan.credit import run_requests
from plan.fork import candidates
from plan.gate import to_rollout
from plan.lean_checks import judge, plan_requests

MAX_TOKENS = 1024
LEAD_BY = re.compile(r"^\s*by(?=\s)")


def sample_seed(seed: int, step: int, i: int) -> int:
    """Same as common.trainer.sample_seed, without importing torch."""
    return int(np.random.SeedSequence([seed, step, i]).generate_state(1)[0] % (2 ** 31))


def lead_by(s: dict) -> tuple[dict, int]:
    """ProofNet statements end in `:=`, so completions start with ` by`; the plan parser wants the proof
    after `by`. Moves that `by` into the statement (same code, later proof_offset)."""
    m = LEAD_BY.match(s["completion"])
    if not m:
        return s, 0
    k = m.end()
    return {**s, "completion": s["completion"][k:], "proof_offset": s["proof_offset"] + k}, k


def certify(groups: dict, msgs: dict, verifier, max_certify: int, max_parents: int) -> list[dict]:
    """groups: (trial, problem) -> failed samples. Returns [{trial, problem_id, parents: [{k, prefix}]}]."""
    pcfg = preset("full", use_truth=False, use_necessity=False)
    picks = []
    for (t, p), ss in groups.items():
        rolls = []
        for s in ss:
            m = msgs.get(s["code"])
            if m is None:
                continue
            s2, shift = lead_by(s)
            r = to_rollout({**s2, "verify": m})
            r.truncated = bool(s.get("truncated"))
            rolls.append(((s, shift), r))
        cands = candidates([r for _, r in rolls], pcfg)[:max_certify]
        picks += [((t, p), rolls[k][0], an, v0) for k, an, v0 in cands]
    reqs = [plan_requests(an, pcfg) for _, _, an, _ in picks]
    flat = [q for rs in reqs for q in rs]
    print(f"certifying {len(picks)} failures with {len(flat)} skeleton compiles", flush=True)
    results = run_requests(verifier, flat) if flat else []
    parents: dict = {key: [] for key in groups}
    j = 0
    for (key, (s, shift), an, v0), rs in zip(picks, reqs):
        res, j = results[j:j + len(rs)], j + len(rs)
        if not rs or len(parents[key]) >= max_parents or not judge(an, rs, res, pcfg).sufficient:
            continue
        proof = cut_proof(s["completion"])
        prefix = s["completion"][:shift] + an.proof[:v0].rstrip()
        if an.proof[:v0].strip() and proof.startswith(prefix):
            parents[key].append({"k": s["k"], "prefix": prefix, "rest": proof[len(prefix):]})
    return [{"trial": t, "problem_id": p, "parents": ps} for (t, p), ps in sorted(parents.items())]


def fork_jobs(plans: dict, tr: dict, probs: dict, calls: int, seed: int) -> list[dict]:
    jobs = []
    for (t, p), ps in sorted(plans.items()):
        if not ps:
            continue
        counts = [calls // len(ps) + (i < calls % len(ps)) for i in range(len(ps))]
        for slot, (par, n) in enumerate(zip(ps, counts)):
            if n:
                jobs.append({"trial": t, "problem_id": p, "parent_k": par["k"], "slot": slot, "n": n,
                             "prompt": probs[p]["prompt"] + par["prefix"], "base_prompt": probs[p]["prompt"],
                             "prefix": par["prefix"], "rest": par["rest"],
                             "seed": sample_seed(seed, t, zlib.crc32(f"{p}#{slot}".encode()))})
    return jobs


def generate(jobs: list[dict], a) -> list[list[tuple[str, int, bool]]]:
    """One list of (continuation text, tokens, truncated) per job, with len == job['n']."""
    if a.fake_gen:
        return [[(j["rest"], max(1, len(j["rest"]) // 3), False)] * j["n"] for j in jobs]
    from transformers import AutoTokenizer
    from common.sampler import Sampler
    from common.tokens import TokenBytes, text_and_offsets
    tok = AutoTokenizer.from_pretrained(a.model)
    tb = TokenBytes(tok)
    sampler = Sampler(a.model, 0.85, 2048, 64 if a.adapter else None, a.seed)
    out: list = [None] * len(jobs)
    for n in sorted({j["n"] for j in jobs}):
        idx = [i for i, j in enumerate(jobs) if j["n"] == n]
        ids = [tok(jobs[i]["prompt"]).input_ids for i in idx]
        budgets = [max(32, MAX_TOKENS - (len(x) - len(tok(jobs[i]["base_prompt"]).input_ids))) for x, i in zip(ids, idx)]
        res = sampler.generate(ids, n, 1.0, 0.95, budgets, [jobs[i]["seed"] for i in idx], a.adapter, logprobs=False)
        for i, ss in zip(idx, res):
            out[i] = [(text_and_offsets(s.token_ids, tb)[0], len(s.token_ids), s.finish_reason == "length") for s in ss]
        print(f"generated {n} continuations for {len(idx)} parents", flush=True)
    return out
