"""Generates eval samples (no Lean): n completions per problem at T=1.0, top-p 0.95, 1024 tokens,
optionally through a LoRA adapter. Output is verified later by common.eval_verify on any CPU box.

    python -m common.eval_generate --data /data/datasets/ds/minif2f.jsonl --split test --fmt E1 \
        --n 32 --seed 0 --out outputs/eval/base_minif2f_E1.jsonl.gz [--adapter path] [--limit 20]
    --fmt train reads training prompts ({id, prompt} jsonl) as they are.
"""
from __future__ import annotations

import argparse
import gzip
import json

from common.code import build_code, split_prompt
from common.prompt_format import proof_text, prompt_ids
from common.data import eval_problems, load_jsonl
from common.trainer import sample_seed
from common.tokens import TokenBytes, text_and_offsets
from common.types import Rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--fmt", default="E1")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/data/models/STP_model_Lean_0320")
    ap.add_argument("--adapter")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_memory", type=float, default=0.85)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--lora_rank", type=int, default=64)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from common.sampler import Sampler
    tok = AutoTokenizer.from_pretrained(a.model)
    tb = TokenBytes(tok)
    if a.fmt == "train":
        probs = [{"id": r["id"], "prompt": r["prompt"]} for r in load_jsonl(a.data)][: a.limit]
    else:
        probs = eval_problems(a.data, a.split, a.fmt)[: a.limit]
    sampler = Sampler(a.model, a.gpu_memory, max(2048, a.max_tokens + 1024), a.lora_rank if a.adapter else None, a.seed)
    ids = [prompt_ids(tok, p["prompt"]) for p in probs]
    seeds = [sample_seed(a.seed, 0, i) for i in range(len(probs))]
    outs = sampler.generate(ids, a.n, a.temperature, a.top_p, a.max_tokens, seeds, a.adapter, logprobs=False)
    with gzip.open(a.out, "wt") as f:
        for p, ss in zip(probs, outs):
            header, stmt = split_prompt(p["prompt"])
            for k, s in enumerate(ss):
                text, _ = text_and_offsets(s.token_ids, tb)
                r = Rollout(p["id"], stmt, p["prompt"], text, header=header)
                code, off = build_code(r, proof_text(text))
                f.write(json.dumps({"problem_id": p["id"], "k": k, "completion": text, "code": code,
                                    "proof_offset": off, "n_tokens": len(s.token_ids),
                                    "truncated": s.finish_reason == "length"}, ensure_ascii=False) + "\n")
    print(f"wrote {sum(len(s) for s in outs)} samples for {len(probs)} problems to {a.out}")


if __name__ == "__main__":
    main()
