"""Test-time RL bookkeeping: solved problems are drawn less often, coverage counts any verified rollout but keeps a
free-only count, the state rebuilt from rollout files equals the live one, and the base expectation at a matched
budget uses the unbiased estimator inside the base sample count. Free and hinted prompts differ only in the
trailing newline, and free rollouts are built from the free prompts."""
import gzip
import json

import numpy as np

from common import ttrl as tt
from common.opener import OpenerConfig, sample_groups
from common.train_config import TrainConfig
from common.tests.test_opener import FakeSampler, Tok, tb


def problems(n):
    return [{"id": f"p{i}", "prompt": f"P{i} := by", "free_prompt": f"P{i} := by\n"} for i in range(n)]


def test_pick_downweights_solved():
    probs = problems(20)
    cov = tt.Coverage()
    tt.add(cov, 1, [(f"p{i}", "", True, "c") for i in range(10)])
    hits = np.zeros(20)
    for s in range(300):
        for i in tt.pick(probs, cov, 4, 0, s, 0.1):
            hits[i] += 1
    assert hits[10:].sum() > 5 * hits[:10].sum()
    assert len(set(tt.pick(probs, cov, 4, 0, 3, 0.1))) == 4
    assert tt.pick(probs, cov, 4, 0, 3, 0.1) == tt.pick(probs, cov, 4, 0, 3, 0.1)


def test_coverage_free_and_hinted(tmp_path):
    cov = tt.Coverage()
    new = tt.add(cov, 1, [("a", "by_contra/prefix", True, "x"), ("a", "", False, "y"), ("b", "", True, "z")])
    new += tt.add(cov, 2, [("a", "", True, "w"), ("b", "", True, "v")])
    assert [x["problem_id"] for x in new] == ["a", "b"] and new[0]["code"] == "x"
    assert cov.first == {"a": 1, "b": 1} and cov.first_free == {"a": 2, "b": 1}
    assert cov.n == {"a": 3, "b": 2} and cov.n_free == {"a": 2, "b": 2}
    (tmp_path / "rollouts").mkdir()
    for step, rows in ((1, [("a", "by_contra/prefix", True), ("a", "", False), ("b", "", True)]),
                       (2, [("a", "", True), ("b", "", True)]), (3, [("c", "", True)])):
        with gzip.open(tmp_path / f"rollouts/step_{step:05d}.jsonl.gz", "wt") as f:
            for pid, op, ok in rows:
                f.write(json.dumps({"problem_id": pid, "verify": {"passed": ok}, **({"opener": op} if op else {})}) + "\n")
    back = tt.rebuild(str(tmp_path), 2)
    assert back.first == cov.first and back.first_free == cov.first_free and back.n == cov.n
    m = tt.metrics(cov, ["a", "b", "c"], {})
    assert m["coverage"] == 2 and m["coverage_free"] == 2 and m["samples_total"] == 5 and m["samples_unsolved_mean"] == 0


def test_base_expected():
    cov = tt.Coverage()
    tt.add(cov, 1, [("a", "", False, "")] * 4 + [("b", "", False, "")] * 2 + [("b", "h", False, "")] * 2)
    base = {"a": {"n": 8, "c": 1}, "b": {"n": 8, "c": 0, "hn": 4, "hc": 2}}
    e = tt.base_expected(base, cov, ["a", "b"])
    assert abs(e["base_cov_matched"] - 0.5) < 1e-9
    assert abs(e["base_mix_cov_matched"] - (0.5 + 1 - 0.25)) < 1e-9
    assert abs(tt.miss_prob(8, 1, 16) - (7 / 8) ** 16) < 1e-12


def test_free_rollouts_use_free_prompts():
    tok = Tok()
    tc = TrainConfig(run_dir="/tmp/x", group_size=8, max_tokens=32)
    cfg = OpenerConfig(frac=0.25, variants=[["by_contra", "prefix"]])
    ids_of = {"h": tok("\n  by_contra", add_special_tokens=False).input_ids}
    batch = problems(2)
    free_batch = [{**p, "prompt": p["free_prompt"]} for p in batch]
    hint_ids = [tok(p["prompt"]).input_ids for p in batch]
    free_ids = [tok(p["prompt"]).input_ids for p in free_batch]
    sampler = FakeSampler()
    groups = sample_groups(sampler, batch, hint_ids, cfg, ids_of, {}, lambda i, j: 10 * i + j, tc, None, tb,
                           (free_batch, free_ids))
    for g, fi, hi in zip(groups, free_ids, hint_ids):
        assert len(g) == 8 and sum(bool(r.opener) for r in g) == 2
        for r in g:
            assert r.prompt_token_ids == (hi if r.opener else fi)
            assert r.prompt.endswith(":= by") == bool(r.opener)
