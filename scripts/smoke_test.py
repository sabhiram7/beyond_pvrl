"""Smoke test: 4 proofs each for 3 miniF2F-valid problems from one model (stp|goedel|dsv2), verified with Lean."""
import json
import sys
import time

from prover.data import minif2f
from prover.generate import load, sample_codes
from verifier.pool import verify_many

N_PROBLEMS, N_SAMPLES = 3, 4


def main(key):
    statements = minif2f("valid")[:N_PROBLEMS]
    t0 = time.time()
    codes = sample_codes(load(key), key, statements, N_SAMPLES)
    print(f"generation: {time.time() - t0:.1f}s", flush=True)
    json.dump(codes, open(f"/data/logs/codes_{key}.json", "w"))
    items = [(s, c) for s, cs in zip(statements, codes) for c in cs]
    t1 = time.time()
    results = verify_many(items, workers=4)
    print(f"verification: {time.time() - t1:.1f}s")
    for i, s in enumerate(statements):
        rs = results[i * N_SAMPLES:(i + 1) * N_SAMPLES]
        print(s.split("\n")[0][:70], [(r["reason"]) for r in rs])
    print(f"SMOKE {key}: {sum(r['ok'] for r in results)}/{len(results)} pass")
    print("sample completion:\n" + codes[0][0][:600])


main(sys.argv[1])
