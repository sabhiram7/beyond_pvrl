"""Samples the base model on the screen prompts, n completions each, and appends them to a gz jsonl. Stops at
a wall-clock limit; rerun to continue where it stopped. No adapter and no logprobs, so it runs at full speed.

    python -m hard.screen_gen --screen screen.jsonl --out samples.jsonl.gz --n 16 --model ... --minutes 45
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import zlib

from common.data import load_jsonl


def done_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    with gzip.open(path, "rt") as f:
        try:
            return {json.loads(x)["id"] for x in f}
        except EOFError:
            return set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--memory", type=float, default=0.85)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from common.sampler import Sampler
    tok = AutoTokenizer.from_pretrained(a.model)
    done = done_ids(a.out)
    rows = [r for r in load_jsonl(a.screen) if r["id"] not in done]
    s = Sampler(a.model, a.memory, 2048, None, 0)
    t0 = time.time()
    total = 0
    for k in range(0, len(rows), a.batch):
        if (time.time() - t0) / 60 > a.minutes:
            break
        chunk = rows[k:k + a.batch]
        ids = [tok(r["prompt"]).input_ids for r in chunk]
        seeds = [zlib.crc32(r["id"].encode()) % (2 ** 31) for r in chunk]
        out = s.generate(ids, a.n, a.temperature, a.top_p, a.max_tokens, seeds, None, logprobs=False)
        with gzip.open(a.out, "at") as f:
            for r, ss in zip(chunk, out):
                f.write(json.dumps({"id": r["id"], "samples": [tok.decode(x.token_ids, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False) for x in ss],
                                    "lens": [len(x.token_ids) for x in ss]}, ensure_ascii=False) + "\n")
        total += len(chunk) * a.n
        el = time.time() - t0
        print(f"[gen] prompts {k + len(chunk)}/{len(rows)} samples {total} {total / el:.1f}/s tokens/sample "
              f"{sum(len(x.token_ids) for ss in out for x in ss) / max(1, len(chunk) * a.n):.0f} {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
