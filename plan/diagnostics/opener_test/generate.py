"""Samples proofs with the base model (GPU, vLLM) for every (problem, opener, style) cell, with the opener
prefilled after `:= by`, plus free cells (no prefill) for the problems the ceiling test did not cover (--free_all: for every problem).
Prompt, sampling and code building follow common.eval_generate (format E1, T=1.0, top-p 0.95, 1024
tokens). Writes shards split by sample index, so verifying shards in order fills every cell evenly.

    python -m plan.diagnostics.opener_test.generate --problems problems.jsonl --n 16 --free_n 384 --out_dir samples
"""
from __future__ import annotations

import argparse
import os

from common.code import PREFIX, cut_proof
from plan.diagnostics.opener_test.openers import cells, prefill
from plan.repair.io import read, write


def jobs(problems, n, free_n, free_all=False):
    for i, p in enumerate(problems):
        for j, (o, s) in enumerate(cells()):
            yield p, o, s, n, (i, j)
        if free_n and (free_all or p["base_c"] > 0):
            yield p, "free", "free", free_n, (i, 999)


def shard_of(k: int, n: int, shards: int) -> int:
    return k * shards // n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--free_n", type=int, default=384)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="/data3/venkatavks/arl_hard/models/STP_model_Lean_0320")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--free_all", action="store_true")
    ap.add_argument("--gpu_memory", type=float, default=0.85)
    a = ap.parse_args()
    import numpy as np
    from transformers import AutoTokenizer
    from common.sampler import Sampler
    from common.tokens import TokenBytes, text_and_offsets

    problems = read(a.problems)[: a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    tb = TokenBytes(tok)
    js = list(jobs(problems, a.n, a.free_n, a.free_all))
    print(f"{len(js)} cells, {sum(j[3] for j in js)} samples", flush=True)
    sampler = Sampler(a.model, a.gpu_memory, 2048, None, a.seed)
    shards = [[] for _ in range(a.shards)]
    for r in sorted({j[3] for j in js}):
        sub = [j for j in js if j[3] == r]
        ids = [tok(PREFIX + p["header"] + p["statement"] + prefill(o, s)).input_ids for p, o, s, _, _ in sub]
        seeds = [int(np.random.SeedSequence([a.seed, *key]).generate_state(1)[0] % 2 ** 31) for *_, key in sub]
        outs = sampler.generate(ids, r, 1.0, 0.95, 1024, seeds, None, logprobs=False)
        for (p, o, s, _, _), ss in zip(sub, outs):
            head = p["header"] + p["statement"]
            pre = prefill(o, s)
            for k, smp in enumerate(ss):
                text, _ = text_and_offsets(smp.token_ids, tb)
                shards[shard_of(k, r, a.shards)].append(
                    {"problem_id": p["id"], "opener": o, "style": s, "k": k, "completion": pre + text,
                     "code": head + cut_proof(pre + text), "proof_offset": len(head),
                     "n_tokens": len(smp.token_ids), "truncated": smp.finish_reason == "length"})
    os.makedirs(a.out_dir, exist_ok=True)
    for i, rows in enumerate(shards):
        write(f"{a.out_dir}/shard{i}.tmp.jsonl.gz", rows)
    for i in range(a.shards):
        os.rename(f"{a.out_dir}/shard{i}.tmp.jsonl.gz", f"{a.out_dir}/shard{i}.jsonl.gz")
    print(f"wrote {sum(map(len, shards))} samples in {a.shards} shards to {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
