"""Builds Rollout records from sampled token ids: canonical text, char offsets, the code to verify."""
from __future__ import annotations

from common.code import build_code, split_prompt
from common.prompt_format import proof_text
from common.tokens import TokenBytes, text_and_offsets
from common.types import Rollout


def make_rollout(problem: dict, prompt_ids: list[int], sample, token_bytes: TokenBytes) -> Rollout:
    header, statement = split_prompt(problem["prompt"])
    text, offsets = text_and_offsets(sample.token_ids, token_bytes)
    r = Rollout(str(problem["id"]), statement, problem["prompt"], text, list(sample.token_ids), offsets,
                header=header, prompt_token_ids=list(prompt_ids), truncated=(sample.finish_reason == "length"),
                sample_logprobs=list(sample.logprobs))
    r.code, r.proof_offset = build_code(r, proof_text(text))
    return r


def to_record(r: Rollout, adv=None) -> dict:
    d = {"problem_id": r.problem_id, "completion": r.completion, "n_tokens": len(r.token_ids),
         "truncated": r.truncated, "verify": r.verify.to_dict() if r.verify else None}
    if adv is not None:
        d["adv_first"] = float(adv[0]) if len(adv) else 0.0
    return d
