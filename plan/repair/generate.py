"""Samples repairs of the parent proofs with the base model (GPU, vLLM), one variant per run, and
writes them in common.eval_generate's sample format plus parent/variant/prompt-length fields, so
common.eval_verify can check them.

    python -m plan.repair.generate --work <dir> --variant first --r_mid 2 --r_rare 4 --out repairs_first.jsonl.gz
"""
from __future__ import annotations

import argparse
import json

from common.code import PREFIX, cut_proof
from plan.repair.io import read, write
from plan.repair.prompts import build, errors

MAX_PROMPT = 2000


def usable(parents, errs):
    for p in parents:
        e = errs.get(p["code"])
        if e and not e["passed"] and not e["timed_out"] and errors(e["msgs"]):
            yield p, e["msgs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--variant", required=True, choices=["first", "all", "resume"])
    ap.add_argument("--r_mid", type=int, default=2)
    ap.add_argument("--r_rare", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/data3/venkatavks/arl_hard/models/STP_model_Lean_0320")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import numpy as np
    from transformers import AutoTokenizer
    from common.sampler import Sampler
    from common.tokens import TokenBytes, text_and_offsets

    problems = json.load(open(f"{a.work}/problems.json"))
    errs = {r["code"]: r for r in read(f"{a.work}/errors.jsonl")}
    tok = AutoTokenizer.from_pretrained(a.model)
    tb = TokenBytes(tok)
    jobs = []
    for p, msgs in list(usable(read(f"{a.work}/parents.jsonl"), errs))[: a.limit]:
        text, pre = build(a.variant, p, msgs)
        ids = tok(text).input_ids
        if len(ids) <= MAX_PROMPT:
            base_len = len(tok(PREFIX + p["code"][: p["proof_offset"]]).input_ids)
            jobs.append((p, pre, ids, base_len, a.r_rare if problems[p["problem_id"]]["group"] == "rare" else a.r_mid))
    print(f"{len(jobs)} prompts, {sum(j[4] for j in jobs)} samples", flush=True)
    sampler = Sampler(a.model, 0.85, 3072, None, a.seed)
    outs = []
    for r in sorted({j[4] for j in jobs}):
        sub = [(i, j) for i, j in enumerate(jobs) if j[4] == r]
        seeds = [int(np.random.SeedSequence([a.seed, i]).generate_state(1)[0] % 2 ** 31) for i, _ in sub]
        res = sampler.generate([j[2] for _, j in sub], r, 1.0, 0.95, 1024, seeds, None, logprobs=False)
        outs += list(zip([j for _, j in sub], res))

    def rows():
        for (p, pre, ids, base_len, _), ss in outs:
            head = p["code"][: p["proof_offset"]]
            for k, s in enumerate(ss):
                text, _ = text_and_offsets(s.token_ids, tb)
                yield {"problem_id": p["problem_id"], "k": k, "parent_k": p["k"], "variant": a.variant,
                       "completion": text, "code": head + pre + cut_proof(text), "proof_offset": len(head),
                       "n_tokens": len(s.token_ids), "prompt_tokens": len(ids), "fresh_prompt_tokens": base_len, "parent_tokens": p["n_tokens"],
                       "truncated": s.finish_reason == "length"}
    print(f"wrote {write(a.out, rows())} samples to {a.out}")


if __name__ == "__main__":
    main()
