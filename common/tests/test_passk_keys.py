"""summarise keeps distinct statements that share a problem_id apart."""
from common.eval_verify import summarise


def _row(pid, stmt, ok):
    return {"problem_id": pid, "code": stmt + " proof", "proof_offset": len(stmt), "pass_lax": ok, "passed": ok, "timed_out": False}


def test_shared_id_statements_are_separate_problems():
    rows = [_row("a", "thm A1", True)] * 2 + [_row("a", "thm A2", False)] * 2 + [_row("b", "thm B", False)] * 2
    s = summarise(rows, 3, ks=(1,))
    assert abs(s["passed@1"] - 100 / 3) < 0.01


def test_unique_ids_unchanged():
    rows = [_row("a", "thm A", True)] * 2 + [_row("b", "thm B", False)] * 2
    assert summarise(rows, 2, ks=(1,))["passed@1"] == 50.0
