"""Pure parts of the inference-time baselines: trial slicing and round-robin fork allocation."""
from plan.baselines.fork_infer import trials
from plan.baselines.forks import fork_jobs


def test_trials_are_disjoint_halves():
    s = [{"k": i} for i in range(64)]
    tr = trials(s, 32)
    assert len(tr) == 2
    assert [x["k"] for x in tr[0][0]] == list(range(16)) and [x["k"] for x in tr[0][1]] == list(range(16, 32))
    assert [x["k"] for x in tr[1][0]] == list(range(32, 48))
    assert len(trials(s[:40], 32)) == 1


def test_fork_jobs_round_robin_and_matched():
    probs = {"p": {"prompt": "P"}}
    plans = {(0, "p"): [{"k": 1, "prefix": "a", "rest": "x"}, {"k": 2, "prefix": "b", "rest": "y"},
                        {"k": 3, "prefix": "c", "rest": "z"}], (1, "p"): []}
    jobs = fork_jobs(plans, {}, probs, 16, 0)
    assert [j["n"] for j in jobs] == [6, 5, 5] and sum(j["n"] for j in jobs) == 16
    assert jobs[0]["prompt"] == "Pa" and all(j["trial"] == 0 for j in jobs)
    assert fork_jobs(plans, {}, probs, 16, 0)[1]["seed"] == jobs[1]["seed"]


def test_lead_by_moves_by_into_statement():
    from plan.baselines.forks import lead_by
    s = {"completion": " by\n  simp", "proof_offset": 10, "code": "x"}
    s2, k = lead_by(s)
    assert k == 3 and s2["completion"] == "\n  simp" and s2["proof_offset"] == 13
    assert lead_by({"completion": "\n  bye", "proof_offset": 0})[1] == 0
