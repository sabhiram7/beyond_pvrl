"""The failover verifier moves to the next server when the first is unreachable and returns to it later."""
from common.failover_verifier import FailoverVerifier


class Srv:
    def __init__(self, addr, max_wait=None):
        self.addr = addr
        if addr in DOWN:
            raise ConnectionRefusedError(addr)

    def verify_many(self, codes, timeout, all_tactics, offs):
        if self.addr in DOWN:
            raise ConnectionResetError(self.addr)
        return [self.addr] * len(codes)

    def close(self):
        pass


DOWN: set = set()


def test_primary_used_when_up():
    DOWN.clear()
    v = FailoverVerifier(["a", "b"], make=Srv)
    assert v.verify_many(["x"]) == ["a"]


def test_falls_over_and_returns():
    DOWN.clear()
    DOWN.add("a")
    v = FailoverVerifier(["a", "b"], cooldown=2, make=Srv)
    assert v.verify_many(["x"]) == ["b"]
    DOWN.clear()
    assert v.verify_many(["x"]) == ["b"]
    assert v.verify_many(["x"]) == ["b"]
    assert v.verify_many(["x"]) == ["a"]


def test_last_server_error_raises():
    DOWN.clear()
    DOWN.update({"a", "b"})
    v = FailoverVerifier(["a", "b"], make=Srv)
    try:
        v.verify_many(["x"])
    except ConnectionError:
        return
    assert False
