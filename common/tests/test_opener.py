"""Opener exploration with a fake tokenizer and sampler: forced rollouts carry the opener as leading completion
tokens, groups keep size G with the configured forced share, budgets shrink by the opener, the opener tokens
leave the loss only when their advantage is not positive, and the metrics split free from forced passes."""
import numpy as np
import torch

from common.opener import OpenerConfig, opener_metrics, opener_text, opener_token_ids, passes_so_far, \
    plan_requests, sample_groups, weights
from common.train_config import TrainConfig
from common.train_step import loss_tokens, mask_forced
from common.types import Rollout, VerifyResult

PROMPT = "Complete the following Lean 4 code:\n\n```lean4\nimport Mathlib\n\ntheorem t : 1 = 1 := by"


def tb(tid):
    return bytes([tid])


class Tok:
    def __call__(self, text, add_special_tokens=True):
        class E:
            input_ids = list(text.encode())
        return E()


class Sample:
    def __init__(self, ids):
        self.token_ids, self.logprobs, self.finish_reason = ids, [-0.1] * len(ids), "stop"


class FakeSampler:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, n, temperature, top_p, max_tokens, seeds, adapter):
        self.calls.append((prompts, n, max_tokens, seeds))
        return [[Sample(list(b" rfl\n```")) for _ in range(k)] for k in n]


def cfg(**kw):
    return TrainConfig(run_dir="/tmp/x", group_size=8, max_tokens=100, **kw)


def build(oc, n_prompts=2):
    ids_of = opener_token_ids(oc, Tok())
    batch = [{"id": f"p{i}", "prompt": PROMPT} for i in range(n_prompts)]
    pids = [list(PROMPT.encode()) for _ in batch]
    s = FakeSampler()
    groups = sample_groups(s, batch, pids, oc, ids_of, {}, lambda i, j: 7 * i + j, cfg(), None, tb)
    return groups, s, ids_of, pids


def test_groups_and_forced_tokens():
    oc = OpenerConfig(frac=0.5, style="prefix")
    groups, s, ids_of, pids = build(oc)
    assert [len(g) for g in groups] == [8, 8]
    for g in groups:
        forced = [r for r in g if r.opener]
        assert len(forced) == 4
        for r in forced:
            k = r.forced_tokens
            assert r.token_ids[:k] == ids_of[r.opener] and k == len(opener_text(r.opener, "prefix").encode())
            assert r.completion.startswith(opener_text(r.opener, "prefix"))
            assert r.code.endswith(opener_text(r.opener, "prefix") + " rfl\n")
            assert r.prompt_token_ids == pids[0]
            assert len(r.sample_logprobs) == len(r.token_ids)
        assert all(r.forced_tokens == 0 for r in g if not r.opener)
    prompts, ns, budgets, seeds = s.calls[0]
    assert sum(ns) == 16 and len(set(seeds)) == len(seeds)
    for p, b in zip(prompts, budgets):
        assert b == 100 - (len(p) - len(pids[0]))


def test_comment_style_in_completion():
    groups, *_ = build(OpenerConfig(frac=1.0, style="comment"), 1)
    r = groups[0][0]
    assert len(groups[0]) == 8 and all(x.opener for x in groups[0])
    assert r.completion.startswith("\n  -- Strategy: ") and "-- Strategy:" in r.code


def test_frac_zero_is_free_sampling():
    groups, s, *_ = build(OpenerConfig(frac=0.0))
    assert all(not r.opener for g in groups for r in g) and s.calls[0][1] == [8, 8]


def test_success_weights():
    oc = OpenerConfig(sampling="success", prior=1.0)
    w = weights(oc, ["a", "b"], {"a": 3})
    assert np.allclose(w, [0.8, 0.2])
    assert np.allclose(weights(OpenerConfig(), ["a", "b"], {"a": 3}), [0.5, 0.5])
    assert passes_so_far([{"opener_passes": {"a": 1}}, {"opener_passes": {"a": 2, "b": 1}}, {}]) == {"a": 3, "b": 1}


def test_requests_deterministic():
    oc = OpenerConfig()
    ids_of = opener_token_ids(oc, Tok())
    a = plan_requests([[1, 2]], 32, oc, ids_of, {}, lambda i, j: 5 + j, 100)
    b = plan_requests([[1, 2]], 32, oc, ids_of, {}, lambda i, j: 5 + j, 100)
    assert a == b and sum(q[2] for q in a) == 32 and sum(q[2] for q in a if q[1]) == 16


def ro(forced, ok, n=6):
    r = Rollout("p", "t", "x", "c", token_ids=list(range(n)), forced_tokens=forced, opener="o" if forced else "")
    r.verify = VerifyResult(ok)
    return r


def test_mask_forced_drops_only_nonpositive_openers():
    rs = [ro(2, True), ro(2, False), ro(0, False)]
    adv = torch.tensor([[1.0] * 6, [-1.0] * 6, [-1.0] * 6])
    mask = mask_forced(torch.ones(3, 6), rs, adv)
    assert mask[0].tolist() == [1.0] * 6
    assert mask[1].tolist() == [0, 0, 1, 1, 1, 1]
    assert mask[2].tolist() == [1.0] * 6
    assert [loss_tokens(r, a.numpy()) for r, a in zip(rs, adv)] == [6, 4, 6]


def test_metrics():
    groups = [[ro(2, True), ro(2, False), ro(0, False), ro(0, False)], [ro(0, True), ro(2, False)]]
    m = opener_metrics(groups)
    assert m["free_pass"] == 1 / 3 and m["forced_pass"] == 1 / 3
    assert m["opener_pass"] == {"o": 1 / 3} and m["opener_n"] == {"o": 3} and m["opener_passes"] == {"o": 1}
    assert m["groups_free_dead_forced_pass"] == 1


def test_config_off_keeps_digest():
    assert "opener" not in TrainConfig(run_dir="/x").to_json()
    assert "opener" in TrainConfig.load("common/configs/grpo_opener.json").to_json()


def test_replay_fills_only_failed_groups():
    from common.replay import add_replay
    batch = [{"id": "a", "prompt": PROMPT}, {"id": "b", "prompt": PROMPT}, {"id": "c", "prompt": PROMPT}]
    groups = [[ro(0, False), ro(0, False)], [ro(0, True), ro(0, False)], [ro(0, False)]]
    pids = [list(PROMPT.encode())] * 3
    out, n = add_replay(groups, batch, pids, {"a": ["\n  rfl"], "b": ["\n  simp"]}, Tok(), tb, lambda i, j: i + j)
    assert n == 1 and [len(g) for g in out] == [3, 2, 1]
    r = out[0][-1]
    assert r.verify.passed and r.opener == "replay" and r.forced_tokens == len(r.token_ids) == 6
    assert r.code.endswith(":= by\n  rfl")
    assert "free_pass" in opener_metrics(out) and opener_metrics(out)["opener_n"] == {}


def test_opener_set_pick():
    from hard.opener_set import mined_rates, pick
    hard = [{"id": f"h{i}", "rate": r} for i, r in enumerate([0.3, 0.03, 0.1, None, 0.06])]
    rates = mined_rates([{"problem": "h0", "n_samples": 64, "n_pass": 2}, {"problem": "h2", "n_samples": 32,
                                                                           "n_pass": 8}, {"problem": "zz", "n_samples": 32, "n_pass": 1}])
    rare, fill = pick(hard, rates, 0.05, 3)
    assert [r["id"] for r in rare] == ["h0"] and [r["id"] for r in fill] == ["h1", "h4"]


def test_variants_mix_styles():
    oc = OpenerConfig(frac=0.375, variants=[["by_contra", "prefix"], ["interval_cases", "comment"]])
    ids_of = opener_token_ids(oc, Tok())
    assert set(ids_of) == {"by_contra/prefix", "interval_cases/comment"}
    assert bytes(ids_of["by_contra/prefix"]).decode() == "\n  by_contra"
    assert bytes(ids_of["interval_cases/comment"]).decode().startswith("\n  -- Strategy: bound the variables")
    groups, *_ = build(oc)
    assert [sum(bool(r.opener) for r in g) for g in groups] == [3, 3]


def test_menu_file_replaces_variants(tmp_path):
    from common.strategy_menu import load_menu
    p = tmp_path / "menu.json"
    p.write_text('[{"name": "bound", "text": "bound n, then interval_cases"}, {"name": "bc", "prefix": "by_contra h"},'
                 ' {"name": "c", "comment": "-- Plan: induct on n"}]')
    m = load_menu(str(p))
    assert m == {"bound/comment": "  -- Strategy: bound n, then interval_cases\n", "bc/prefix": "  by_contra h",
                 "c/comment": "  -- Plan: induct on n\n"}
    p2 = tmp_path / "menu2.json"
    p2.write_text('{"strategies": {"x": "do x"}}')
    assert load_menu(str(p2)) == {"x/comment": "  -- Strategy: do x\n"}
    oc = OpenerConfig(variants=[["by_contra", "prefix"]], menu=str(p))
    assert set(opener_token_ids(oc, Tok())) == set(m)
    oc = OpenerConfig(variants=[["by_contra", "prefix"]], menu=str(tmp_path / "missing.json"))
    assert set(opener_token_ids(oc, Tok())) == {"by_contra/prefix"}


def test_strategy_config():
    c = TrainConfig.load("common/configs/grpo_strategy.json")
    oc = OpenerConfig(**c.opener)
    assert c.group_size == 8 and int(round(oc.frac * c.group_size)) == 2 and oc.train_hint is False


def test_mask_forced_without_hint_training():
    import torch
    from types import SimpleNamespace
    from common.train_step import mask_forced, loss_tokens
    r = SimpleNamespace(forced_tokens=2, token_ids=[1, 2, 3, 4], given_tokens=0)
    mask = torch.ones(1, 4)
    adv = torch.ones(1, 4)
    mask_forced(mask, [r], adv, train_hint=False)
    assert mask.tolist() == [[0, 0, 1, 1]]
    assert loss_tokens(r, [1, 1, 1, 1], train_hint=False) == 2
    mask = torch.ones(1, 4)
    mask_forced(mask, [r], adv, train_hint=True)
    assert mask.tolist() == [[1, 1, 1, 1]]


def test_dsp2_hint_restates_statement():
    from common.opener import dsp2_hint_ids, hint_texts

    class DspSampler(FakeSampler):
        def generate(self, prompts, n, temperature, top_p, max_tokens, seeds, adapter):
            self.calls.append((prompts, n, max_tokens, seeds))
            return [[Sample(list(b"  rfl\n```")) for _ in range(k)] for k in n]

    oc = OpenerConfig(frac=0.25, variants=[["by_contra", "comment"]])
    batch = [{"id": "p0", "prompt": PROMPT}]
    ids_of = dsp2_hint_ids(hint_texts(oc), Tok(), batch)
    lead = "```lean4\ntheorem t : 1 = 1 := by\n  -- Strategy: argue by contradiction"
    assert bytes(ids_of[0]["by_contra/comment"]).decode().startswith(lead)
    c = cfg(prompt_format="dsp2")
    groups = sample_groups(DspSampler(), batch, [[1]], oc, ids_of, {}, lambda i, j: j, c, None, tb)
    forced = [r for r in groups[0] if r.opener]
    assert len(forced) == 2 and forced[0].forced_tokens == len(ids_of[0]["by_contra/comment"])
    assert forced[0].code.endswith("theorem t : 1 = 1 := by\n  -- Strategy: argue by contradiction with by_contra "
                                   "or contrapose!\n  rfl\n")
    free = [r for r in groups[0] if not r.opener][0]
    assert free.code.endswith(":= by\n  sorry")
