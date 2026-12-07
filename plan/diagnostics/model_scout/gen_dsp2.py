"""Samples DeepSeek-Prover-V2 in non-CoT mode (chat template, their prompt) and writes rows in the
common.eval_generate schema so common.eval_verify can check them.

    python -m plan.diagnostics.model_scout.gen_dsp2 --data /data/datasets/ds/minif2f.jsonl --n 64 \
        --out outputs/eval/dsp2_minif2f.jsonl.gz [--limit 5]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

from common.code import theorem_name
from common.data import load_jsonl
from common.trainer import sample_seed
from common.dsp2_format import extract_proof, user_message


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/data/models/DeepSeek-Prover-V2-7B")
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--gpu_memory", type=float, default=0.9)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # its JIT needs nvcc, which the box lacks
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [r for r in load_jsonl(a.data) if r["split"] == a.split][: a.limit]
    ids = [tok.apply_chat_template([{"role": "user", "content": user_message(r["header"], r["formal_statement"])}],
                                   tokenize=True, add_generation_prompt=True) for r in rows]
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_memory,
              max_model_len=a.max_tokens + 1024, enable_prefix_caching=True, seed=a.seed)
    params = [SamplingParams(n=a.n, temperature=1.0, top_p=0.95, max_tokens=a.max_tokens,
                             seed=sample_seed(a.seed, 0, i)) for i in range(len(rows))]
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ids], params)
    with gzip.open(a.out, "wt") as f:
        for r, o in zip(rows, outs):
            stmt, header = r["formal_statement"], r["header"]
            for k, c in enumerate(o.outputs):
                prefix = header + stmt
                code = prefix + extract_proof(c.text, theorem_name(stmt), stmt)
                f.write(json.dumps({"problem_id": r["name"], "k": k, "completion": c.text, "code": code,
                                    "proof_offset": len(prefix), "n_tokens": len(c.token_ids),
                                    "truncated": c.finish_reason == "length"}, ensure_ascii=False) + "\n")
    print(f"wrote {sum(len(o.outputs) for o in outs)} samples for {len(rows)} problems to {a.out}")


if __name__ == "__main__":
    main()
