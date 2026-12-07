"""Optional replay for the opener arm: when a group has no passing rollout and its problem has mined passing
proofs (hard.mine_rare's file), one of them joins the group as an extra rollout. It was verified when it was
mined, so it is not verified again. All of its tokens count as forced, so they enter the loss only with a
positive advantage, which a lone success in a failed group always has."""
from __future__ import annotations

import collections

import numpy as np

from common.data import load_jsonl
from common.rollouts import make_rollout
from common.types import VerifyResult


def load_mined(path: str) -> dict[str, list[str]]:
    out = collections.defaultdict(list)
    for r in load_jsonl(path):
        out[r["problem"]].append(r["proof"])
    return dict(out)


def replay_rollout(problem: dict, prompt_ids, proof: str, tok, tb):
    ids = tok(proof, add_special_tokens=False).input_ids
    s = type("S", (), {"token_ids": ids, "logprobs": [0.0] * len(ids), "finish_reason": "stop"})
    r = make_rollout(problem, prompt_ids, s, tb)
    r.forced_tokens, r.opener = len(ids), "replay"
    r.verify = VerifyResult(True, reason="replay")
    return r


def add_replay(groups, batch, prompt_ids, mined, tok, tb, seed_fn):
    """Groups with one replayed proof appended where the group failed and a proof exists; and how many were added."""
    out, n = [], 0
    for i, (g, p) in enumerate(zip(groups, batch)):
        proofs = mined.get(str(p["id"]), [])
        if proofs and not any(r.verify.passed for r in g):
            k = int(np.random.default_rng(seed_fn(i, 999)).integers(len(proofs)))
            g = g + [replay_rollout(p, prompt_ids[i], proofs[k], tok, tb)]
            n += 1
        out.append(g)
    return out, n
