"""Splits each verify_many call between a pool on this machine and the remote pool, in parallel, so a GPU box can use
its own CPUs and vivi's at once. `local_frac` of the distinct codes go local, spread evenly through the batch.
ARL_LEAN_LOCAL_FRAC_FILE, when that file exists, overrides it on every call, so a running job can follow a pool resize."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor


def split_indices(n: int, frac: float) -> tuple[list[int], list[int]]:
    local = [i for i in range(n) if int((i + 1) * frac) > int(i * frac)]
    chosen = set(local)
    return local, [i for i in range(n) if i not in chosen]


def current_frac(default: float) -> float:
    path = os.environ.get("ARL_LEAN_LOCAL_FRAC_FILE", "")
    try:
        return min(1.0, max(0.0, float(open(path).read()))) if path else default
    except (OSError, ValueError):
        return default


class SplitVerifier:
    def __init__(self, local, remote, local_frac: float):
        self.local, self.remote, self.frac = local, remote, local_frac
        self.ex = ThreadPoolExecutor(2)

    def verify_many(self, codes, timeout=15.0, all_tactics=False, proof_offsets=None):
        offs = proof_offsets or [None] * len(codes)
        lo, re = split_indices(len(codes), current_frac(self.frac))

        def run(v, idx):
            if not idx:
                return []
            return v.verify_many([codes[i] for i in idx], timeout, all_tactics, [offs[i] for i in idx])

        a, b = self.ex.submit(run, self.local, lo), self.ex.submit(run, self.remote, re)
        out = [None] * len(codes)
        for idx, res in ((lo, a.result()), (re, b.result())):
            for i, r in zip(idx, res):
                out[i] = r
        return out

    def close(self):
        self.local.close()
        self.remote.close()
        self.ex.shutdown()
