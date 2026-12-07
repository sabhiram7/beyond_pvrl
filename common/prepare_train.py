"""Draws the 10k RL training prompts from kfdong/STP_Lean_0320 (uniform over rows, seed 0), dropping
duplicates, prompts over 512 tokens, MiniF2F/ProofNet valid+test look-alikes, and statements that do
not elaborate with `sorry`. Writes one jsonl row per prompt and a stats json next to it.

    python -m common.prepare_train --out /data/datasets/train_10k.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import json

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from common.code import PREFIX, split_prompt
from common.data import contamination_keys, is_contaminated, load_jsonl
from common.verifier import make_verifier


def eval_statements(ds_dir: str, stp_dir: str) -> list[str]:
    out = [r["formal_statement"] for f in ("minif2f.jsonl", "proofnet.jsonl") for r in load_jsonl(f"{ds_dir}/{f}")]
    out += [r["formal_statement"] for r in json.load(open(f"{stp_dir}/miniF2F_lean.json"))]
    out += [r["formal_statement"] for r in load_jsonl(f"{stp_dir}/proofnet.jsonl")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="/data/models/STP_model_Lean_0320")
    ap.add_argument("--ds_dir", default="/data/datasets/ds")
    ap.add_argument("--stp_dir", default="/data/datasets/stp_assets")
    ap.add_argument("--max_prompt_tokens", type=int, default=512)
    args = ap.parse_args()

    files = sorted(glob.glob(snapshot_download("kfdong/STP_Lean_0320", repo_type="dataset") + "/**/*.parquet",
                             recursive=True))
    table = pq.read_table(files, columns=["prompt", "tag"]) if len(files) == 1 else \
        __import__("pyarrow").concat_tables([pq.read_table(f, columns=["prompt", "tag"]) for f in files])
    prompts, tags = table.column("prompt").to_pylist(), table.column("tag").to_pylist()
    tok = AutoTokenizer.from_pretrained(args.model)
    keys = contamination_keys(eval_statements(args.ds_dir, args.stp_dir))
    order = np.random.default_rng(args.seed).permutation(len(prompts))
    stats, seen, cands = collections.Counter(), set(), []
    for idx in order:
        p = prompts[idx]
        if p in seen:
            stats["duplicate"] += 1
            continue
        seen.add(p)
        if not p.startswith(PREFIX):
            stats["bad_prefix"] += 1
            continue
        header, stmt = split_prompt(p)
        if is_contaminated(stmt, keys):
            stats["contaminated"] += 1
            continue
        if len(tok(p).input_ids) > args.max_prompt_tokens:
            stats["too_long"] += 1
            continue
        cands.append({"id": f"stp_{int(idx)}", "row": int(idx), "tag": tags[idx], "prompt": p, "header": header})
        if len(cands) >= int(args.n * 1.3):
            break
    verifier = make_verifier()
    keep = []
    for start in range(0, len(cands), 512):
        chunk = cands[start:start + 512]
        res = verifier.verify_many([c["header"] + split_prompt(c["prompt"])[1] + "\n  sorry" for c in chunk], 60.0)
        for c, r in zip(chunk, res):
            ok = not r.timed_out and not r.crashed and not any(m["severity"] == "error" for m in r.messages)
            stats["kept" if ok else "statement_fails"] += 1
            if ok:
                keep.append(c)
        if len(keep) >= args.n:
            break
    if len(keep) < args.n:
        raise SystemExit(f"only {len(keep)} prompts passed the filters; raise the candidate pool")
    keep = keep[:args.n]
    stats["headers"] = len({c["header"] for c in keep})
    stats["tags"] = dict(collections.Counter(c["tag"] for c in keep))
    with open(args.out, "w") as f:
        for c in keep:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(stats, open(args.out + ".stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
    verifier.close()


if __name__ == "__main__":
    main()
