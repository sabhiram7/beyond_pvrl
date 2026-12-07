"""The split verifier sends the right share to each side and puts results back in order."""
from common.split_verifier import SplitVerifier, split_indices
from common.types import VerifyResult


class Fake:
    def __init__(self, tag):
        self.tag, self.calls = tag, []

    def verify_many(self, codes, timeout, all_tactics, offs):
        self.calls.append(list(codes))
        return [VerifyResult(True, reason=f"{self.tag}:{c}") for c in codes]

    def close(self):
        pass


def test_split_share():
    lo, re = split_indices(10, 0.4)
    assert len(lo) == 4 and len(re) == 6 and sorted(lo + re) == list(range(10))
    assert split_indices(5, 0.0) == ([], [0, 1, 2, 3, 4])


def test_order_and_routing():
    a, b = Fake("L"), Fake("R")
    v = SplitVerifier(a, b, 0.5)
    out = v.verify_many([f"c{i}" for i in range(6)], 60.0, True, list(range(6)))
    assert [r.reason.split(":")[1] for r in out] == [f"c{i}" for i in range(6)]
    assert len(a.calls[0]) == 3 and len(b.calls[0]) == 3
    v.close()


def test_frac_file_overrides(tmp_path, monkeypatch):
    from common.split_verifier import current_frac
    p = tmp_path / "frac"
    monkeypatch.setenv("ARL_LEAN_LOCAL_FRAC_FILE", str(p))
    assert current_frac(0.3) == 0.3
    p.write_text("0.6\n")
    assert current_frac(0.3) == 0.6
    p.write_text("junk")
    assert current_frac(0.3) == 0.3
