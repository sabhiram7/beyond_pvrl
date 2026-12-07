"""Work-stealing verification: results come back in input order whichever backend verified them, a slow backend
takes fewer chunks, a failing remote's chunks are redone elsewhere, and the backends file is re-read when it changes."""
import os
import time

from common import pull_verifier as pv


class Fake:
    def __init__(self, tag, delay=0.0, fail=False):
        self.tag, self.delay, self.fail, self.seen = tag, delay, fail, 0

    def verify_many(self, codes, timeout=15.0, all_tactics=False, proof_offsets=None):
        if self.fail:
            raise ConnectionError("down")
        time.sleep(self.delay)
        self.seen += len(codes)
        return [(self.tag, c) for c in codes]


def make(tmp_path, monkeypatch, lines, remotes):
    f = tmp_path / "backends.txt"
    f.write_text(lines)
    monkeypatch.setattr("common.verifier_server.RemoteVerifier", lambda addr: remotes[addr])
    return f


def test_order_and_stealing(tmp_path, monkeypatch):
    fast, slow = Fake("fast"), Fake("slow", delay=0.05)
    f = make(tmp_path, monkeypatch, "fast 1\nslow 1  # comment\n", {"fast": fast, "slow": slow})
    v = pv.PullVerifier(str(f))
    codes = [f"c{i}" for i in range(80)]
    out = v.verify_many(codes)
    assert [c for _, c in out] == codes
    assert fast.seen > slow.seen and fast.seen + slow.seen == 80


def test_failing_remote_falls_back(tmp_path, monkeypatch):
    local = Fake("local")
    f = make(tmp_path, monkeypatch, "dead 2\n", {"dead": Fake("dead", fail=True)})
    out = pv.PullVerifier(str(f), local, 1).verify_many(["a", "b", "c", "d", "e", "f"])
    assert out == [("local", c) for c in "abcdef"]


def test_file_reread(tmp_path, monkeypatch):
    a, b = Fake("a"), Fake("b")
    f = make(tmp_path, monkeypatch, "a 1\n", {"a": a, "b": b})
    v = pv.PullVerifier(str(f))
    v.verify_many(["x"])
    f.write_text("b 1\n")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert v.verify_many(["y"]) == [("b", "y")]
