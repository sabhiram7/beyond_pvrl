"""Checks the screen's stopping rules and statement-error location without Lean."""
from hard.screen_verify import next_jobs, statement_error, update
from common.types import VerifyResult


def fresh(n=2):
    return {f"p{i}": {"n": 0, "c": 0, "stop": ""} for i in range(n)}


def test_easy_stop():
    s = fresh(1)
    for ok in (True, True, True):
        update(s, "p0", ok, False, 3)
    assert s["p0"]["stop"] == "easy"


def test_hard_keeps_going():
    s = fresh(1)
    for ok in (False, True, False, False, True, False, False):
        update(s, "p0", ok, False, 3)
    assert s["p0"]["stop"] == ""


def test_statement_stop_and_job_order():
    s = fresh(2)
    update(s, "p0", False, True, 3)
    jobs = next_jobs(s, {"p0": ["a"] * 8, "p1": ["a"] * 8}, 2, 10)
    assert jobs == [("p1", 0), ("p1", 1)]


def test_statement_error_location():
    prefix = "import Mathlib\n\ntheorem t (x : ℝ) : x = x := by"
    in_stmt = VerifyResult(False, messages=[{"severity": "error", "line": 3, "col": 12, "text": "unknown"}])
    at_by = VerifyResult(False, messages=[{"severity": "error", "line": 3, "col": len(prefix.split("\n")[-1]) - 2, "text": "unsolved goals"}])
    in_proof = VerifyResult(False, messages=[{"severity": "error", "line": 4, "col": 2, "text": "linarith failed"}])
    assert statement_error(in_stmt, prefix)
    assert not statement_error(at_by, prefix)
    assert not statement_error(in_proof, prefix)


def test_tier():
    from hard.build_set import tier
    base = {"stmt_err": False, "to": 0}
    assert tier({**base, "n": 8, "c": 1}, False, 8, .35) == "band"
    assert tier({**base, "n": 4, "c": 3}, False, 8, .35) == "easy"
    assert tier({**base, "n": 8, "c": 0}, True, 8, .35) == "zero"
    assert tier({**base, "n": 8, "c": 0}, False, 8, .35) == "unknown"
    assert tier({"stmt_err": True, "to": 0, "n": 2, "c": 0}, True, 8, .35) == "statement"


def test_false_goal():
    from hard.build_set import false_goal
    s = "theorem t (x : ℝ) (h : x < 0) (k : 0 < x) : x ^ 2 = 1 := by"
    assert false_goal(s) == "theorem t (x : ℝ) (h : x < 0) (k : 0 < x) : False := by"


def test_other_repls_survives_exiting_process(monkeypatch):
    import psutil
    from hard.screen_verify import other_repls

    def gone(self):
        raise psutil.NoSuchProcess(self.pid, "sh")

    monkeypatch.setattr(psutil.Process, "name", gone)
    assert other_repls() == 0


def test_check_set_flags():
    from hard.check_set import problems
    from hard.leakage import Index
    from hard.sources import make_prompt
    good = {"id": "a", "prompt": make_prompt("theorem a (x : ℕ) : x + 0 = x := by")}
    dup = {"id": "a", "prompt": make_prompt("theorem b (y : ℕ) : y + 0 = y := by sorry")}
    bad = problems([good, dup], Index(["theorem q (n : ℤ) : n ^ 2 ≥ 0 := by"]))
    assert bad["dup_id"] == 1 and bad["dup_statement"] == 1 and bad["statement_end"] == 1 and bad["sorry"] == 1
