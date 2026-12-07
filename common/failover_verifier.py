"""Uses the first Lean server that answers: a call goes to the primary, and if it cannot be reached within a short
wait the call is redone on the next one. After a failure the primary is skipped for `cooldown` calls and then tried
again, so a dropped tunnel costs one short wait rather than stalling training."""
from __future__ import annotations

import sys

from common.verifier_server import RETRYABLE, RemoteVerifier


class FailoverVerifier:
    def __init__(self, addresses: list[str], wait: float = 60.0, cooldown: int = 10, make=RemoteVerifier):
        self.addresses, self.wait, self.cooldown, self.make = addresses, wait, cooldown, make
        self.clients: dict[int, object] = {}
        self.skip = [0] * len(addresses)

    def _client(self, i: int):
        if i not in self.clients:
            self.clients[i] = self.make(self.addresses[i], max_wait=self.wait if i < len(self.addresses) - 1 else None)
        return self.clients[i]

    def verify_many(self, codes, timeout=15.0, all_tactics=False, proof_offsets=None):
        last = len(self.addresses) - 1
        for i in range(len(self.addresses)):
            if self.skip[i] > 0 and i < last:
                self.skip[i] -= 1
                continue
            try:
                return self._client(i).verify_many(codes, timeout, all_tactics, proof_offsets)
            except RETRYABLE as e:
                if i == last:
                    raise
                print(f"[failover] {self.addresses[i]} unreachable ({type(e).__name__}); using {self.addresses[i + 1]}",
                      file=sys.stderr, flush=True)
                self.clients.pop(i, None)
                self.skip[i] = self.cooldown
        raise RuntimeError("no Lean server answered")

    def close(self):
        for c in self.clients.values():
            c.close()
