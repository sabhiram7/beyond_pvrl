"""One Lean worker pool shared by several trainers on one machine, served over a local socket.

    python -m common.verifier_server --port 50051 --workers 200      # on the box, once
    ARL_LEAN_SERVER=127.0.0.1:50051 python -m common.trainer ...     # each trainer uses it via make_verifier()

If the server dies, a client keeps reconnecting with exponential backoff (up to ARL_LEAN_RETRY_S, default
1800 s) and resends the whole batch; verification is idempotent, so a batch cut off mid-way is safe to redo.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from multiprocessing.managers import BaseManager

AUTHKEY = b"arl-lean"


class _Manager(BaseManager):
    pass


RETRYABLE = (ConnectionError, EOFError, OSError)


class RemoteVerifier:
    def __init__(self, address: str, max_wait: float | None = None, first_delay: float = 1.0):
        host, port = address.rsplit(":", 1)
        self.address = (host, int(port))
        self.max_wait = float(os.environ.get("ARL_LEAN_RETRY_S", 1800)) if max_wait is None else max_wait
        self.first_delay = first_delay
        _Manager.register("verifier")
        self.proxy = None
        self._retry(lambda: None)

    def _connect(self):
        mgr = _Manager(address=self.address, authkey=AUTHKEY)
        mgr.connect()
        self.mgr, self.proxy = mgr, mgr.verifier()

    def _retry(self, call):
        t0, delay = time.time(), self.first_delay
        while True:
            try:
                if self.proxy is None:
                    self._connect()
                return call()
            except RETRYABLE as e:
                self.proxy = None
                if time.time() - t0 > self.max_wait:
                    raise
                print(f"[remote_verifier] {type(e).__name__}: {e}; retrying in {delay:.0f}s", file=sys.stderr, flush=True)
                time.sleep(delay)
                delay = min(delay * 2, 60.0)

    def verify_many(self, codes, timeout=15.0, all_tactics=False, proof_offsets=None):
        return self._retry(lambda: self.proxy.verify_many(codes, timeout, all_tactics, proof_offsets))

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--factory", default="common.verifier:Verifier", help="module:callable(workers) (tests)")
    a = ap.parse_args()
    mod, fn = a.factory.split(":")
    v = getattr(importlib.import_module(mod), fn)(a.workers)
    _Manager.register("verifier", callable=lambda: v)
    mgr = _Manager(address=("127.0.0.1", a.port), authkey=AUTHKEY)
    print(f"[verifier_server] {a.workers} workers on 127.0.0.1:{a.port}", flush=True)
    mgr.get_server().serve_forever()


if __name__ == "__main__":
    main()
