"""Gate diagnostic: structure-only run end to end, and the summary arithmetic."""
import json
import subprocess
import sys

from plan.gate_stats import summarize
from plan.tests.helpers import THM, code_of, msg_at


def _sample(pid, completion, passed, msgs=()):
    return {"problem_id": pid, "theorem": THM, "completion": completion,
            "verify": {"passed": passed, "messages": list(msgs), "axioms": [], "timed_out": False, "seconds": 1}}


def test_gate_cli_without_lean(tmp_path):
    proof = "\n  have h : x ≤ 1 := by nlinarith\n  linarith\n```"
    rows = [_sample("a", proof, False, [msg_at(code_of(THM, proof), "nlinarith")]),
            _sample("a", "\n  nlinarith [h₀]\n```", True),
            _sample("b", "\n  nlinarith [h₀]\n```", False, [msg_at(code_of(THM, "\n  nlinarith [h₀]\n"), "nlinarith")])]
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    out = tmp_path / "out"
    res = subprocess.run([sys.executable, "-m", "plan.gate", "--samples", str(path), "--out", str(out), "--no-lean"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["samples"] == 3 and summary["failed"] == 2
    assert summary["failed_with_claim_share"] == 0.5
    assert summary["gate_pass"] is False
    assert summary["pvrl_mislabel_rate"] is not None


def test_summary_shares_and_gate():
    base = {"passed": False, "abstain": "", "type": "real", "valid": True, "sufficient": True,
            "tested": [1], "refuted": {}, "unnecessary": [], "n_claims": 1}
    rows = [dict(base, problem_id=str(k)) for k in range(8)]
    rows[0] = dict(rows[0], refuted={"1": "neg"})
    rows[1] = dict(rows[1], sufficient=False)
    rows += [dict(base, problem_id="z", n_claims=0), dict(base, problem_id="z", passed=True)]
    s = summarize(rows)
    assert s["failed_with_claim_share"] == round(8 / 9, 4)
    assert s["refuted_share"] == 0.125 and s["insufficient_share"] == 0.125
    assert s["refuted_or_insufficient_share"] == 0.25
    assert s["refuter_hit_rate"] == 0.125 and s["gate_pass"] is True
