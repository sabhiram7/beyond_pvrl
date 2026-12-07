"""Spreads each verify_many call over a local pool and any number of remote pools by work stealing: the codes go into
a queue in small chunks, and every backend keeps pulling chunks until the queue is empty, so a slow or shrunken pool
just takes fewer. Remote pools are listed in a file, one `host:port threads` per line, re-read whenever it changes,
so a pool can be added or dropped while a run is going. Each remote thread holds its own connection.

    ARL_LEAN_BACKENDS_FILE=/data/lean_backends.txt ARL_LEAN_LOCAL_WORKERS=8 python -m common.trainer ...
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time

CHUNK = int(os.environ.get("ARL_LEAN_CHUNK", "4"))


def read_backends(path: str) -> list[tuple[str, int]]:
    out = []
    for line in open(path):
        parts = line.split("#", 1)[0].split()
        if parts:
            out.append((parts[0], int(parts[1]) if len(parts) > 1 else 4))
    return out


class PullVerifier:
    def __init__(self, path: str, local=None, local_threads: int = 2):
        self.path, self.local, self.local_threads = path, local, local_threads
        self.mtime, self.clients, self.names = None, [], []

    def _refresh(self):
        from common.verifier_server import RemoteVerifier
        mtime = os.path.getmtime(self.path)
        if mtime == self.mtime:
            return
        spec = read_backends(self.path)
        self.clients = [RemoteVerifier(addr) for addr, threads in spec for _ in range(threads)]
        self.names = [addr for addr, threads in spec for _ in range(threads)]
        self.mtime = mtime
        print(f"[pull_verifier] backends {spec}, local threads {self.local_threads if self.local else 0}",
              file=sys.stderr, flush=True)

    def verify_many(self, codes, timeout=15.0, all_tactics=False, proof_offsets=None):
        self._refresh()
        offs = proof_offsets or [None] * len(codes)
        q = queue.Queue()
        for k in range(0, len(codes), CHUNK):
            q.put(list(range(k, min(k + CHUNK, len(codes)))))
        out = [None] * len(codes)
        errors = []
        t0, done, lock = time.time(), {}, threading.Lock()

        def note(name, k, t):
            with lock:
                n, t_old = done.get(name, (0, 0.0))
                done[name] = (n + k, max(t, t_old))

        def worker(v, name):
            while True:
                try:
                    idx = q.get_nowait()
                except queue.Empty:
                    note(name, 0, time.time() - t0)
                    return
                try:
                    res = v.verify_many([codes[i] for i in idx], timeout, all_tactics, [offs[i] for i in idx])
                except Exception as e:
                    q.put(idx)
                    errors.append(e)
                    return
                for i, r in zip(idx, res):
                    out[i] = r
                note(name, len(idx), 0.0)

        backends = [(v, a) for v, a in zip(self.clients, self.names)] + \
            ([(self.local, "local")] * self.local_threads if self.local else [])
        threads = [threading.Thread(target=worker, args=b, daemon=True) for b in backends]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        print(f"[pull_verifier] {len(codes)} codes in {time.time() - t0:.0f}s: " +
              ", ".join(f"{k} {n} done by {t:.0f}s" for k, (n, t) in sorted(done.items())), file=sys.stderr, flush=True)
        if any(r is None for r in out):
            if self.local is None:
                raise RuntimeError(f"no backend could verify the batch: {errors[:3]}")
            rest = [i for i, r in enumerate(out) if r is None]
            for i, r in zip(rest, self.local.verify_many([codes[i] for i in rest], timeout, all_tactics,
                                                         [offs[i] for i in rest])):
                out[i] = r
        return out

    def close(self):
        if self.local:
            self.local.close()
