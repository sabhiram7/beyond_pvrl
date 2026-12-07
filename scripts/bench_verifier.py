"""Measures verifier throughput and peak Lean memory: samples 2 STP proofs for 32 miniF2F-valid problems, then verifies them with 1..N workers."""
import sys
import threading
import time

import psutil

from prover.data import minif2f
from prover.generate import load, sample_codes
from verifier.pool import verify_many


class PeakRss:
    def __init__(self):
        self.peak, self.stop = 0.0, False

    def run(self):
        while not self.stop:
            total = sum(p.info["memory_info"].rss for p in psutil.process_iter(["name", "memory_info"])
                        if p.info["name"] in ("repl", "lean") and p.info["memory_info"])
            self.peak = max(self.peak, total / 1e9)
            time.sleep(0.5)


def measure(items, workers):
    mon = PeakRss()
    th = threading.Thread(target=mon.run, daemon=True)
    th.start()
    t = time.time()
    res = verify_many(items, workers=workers)
    dt = time.time() - t
    mon.stop = True
    print(f"workers={workers} proofs={len(items)} wall={dt:.1f}s proofs_per_s={len(items) / dt:.2f} "
          f"ok={sum(r['ok'] for r in res)} peak_lean_rss_gb={mon.peak:.1f}", flush=True)


def main(worker_counts):
    statements = minif2f("valid")[:32]
    codes = sample_codes(load("stp"), "stp", statements, 2)
    items = [(s, c) for s, cs in zip(statements, codes) for c in cs]
    del codes
    for w in worker_counts:
        measure(items, w)


main([int(x) for x in sys.argv[1:]])
