"""The score functions, eval_verify's summary (statements sharing a problem_id stay apart) and compare."""
from common.compare import compare
from common.eval_verify import summarise
from common.score import mean_score, paired_bootstrap, per_problem


def _row(pid, stmt, ok):
    return {"problem_id": pid, "code": stmt + " proof", "proof_offset": len(stmt), "pass_lax": ok, "passed": ok, "timed_out": False}


def test_shared_id_statements_are_separate_problems():
    rows = [_row("a", "thm A1", True)] * 2 + [_row("a", "thm A2", False)] * 2 + [_row("b", "thm B", False)] * 2
    s = summarise(rows, 3)
    assert abs(s["score_strict"] - 100 / 3) < 0.01 and s["score_lax"] == s["score_strict"]


def test_unique_ids_unchanged():
    rows = [_row("a", "thm A", True)] * 2 + [_row("b", "thm B", False)] * 2
    assert summarise(rows, 2)["score_strict"] == 50.0


def test_score_is_mean_share_and_missing_problem_is_zero():
    counts = {"a": (64, 16), "b": (64, 64), "c": (0, 0)}
    assert per_problem(counts) == {"a": 0.25, "b": 1.0}
    assert mean_score(counts, ["a", "b", "c", "d"]) == 1.25 / 4


def test_paired_bootstrap_and_compare():
    a, b = {f"p{i}": 0.5 for i in range(10)}, {f"p{i}": 0.25 for i in range(10)}
    r = paired_bootstrap(a, b, list(a))
    assert abs(r["diff"] - 0.25) < 1e-12 and abs(r["lo"] - 0.25) < 1e-12 and abs(r["hi"] - 0.25) < 1e-12
    cts = {"base": {"p": (4, 1)}, "pvrl": {"p": (4, 2)}, "ours": {"p": (4, 3)}}
    out = compare(cts, 2, "ours", ["base", "pvrl"])
    assert out["score"] == {"base": 12.5, "pvrl": 25.0, "ours": 37.5}
    assert out["ours-base"][0] == 25.0 and out["ours-pvrl"][0] == 12.5
