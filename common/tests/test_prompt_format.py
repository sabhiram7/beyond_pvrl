"""Prompt and proof round-trips for the STP prompt: the prompt is tokenized as it is, the proof is the completion up to
the first fence, and the code Lean checks is header + statement + that proof."""
from common.code import PREFIX, build_code, cut_proof, split_prompt
from common.prompt_format import proof_text, prompt_ids
from common.train_config import TrainConfig
from common.types import Rollout

HEADER = "import Mathlib\nimport Aesop\nset_option maxHeartbeats 400000\nopen BigOperators Real Nat Topology Rat\n\n"
STMT = "theorem t1 (x : ℝ) (h : 2 * x = 4) : x = 2 := by"
PROOF = "\n  have h2 : x = 2 := by linarith\n  exact h2"


class FakeTok:
    def __call__(self, text):
        return type("E", (), {"input_ids": [len(text)]})()


def test_stp_prompt_and_proof():
    comp = PROOF + "\n```\nchatter"
    assert proof_text(comp) == cut_proof(comp) == PROOF + "\n"
    assert prompt_ids(FakeTok(), "abc") == [3]


def test_stp_code_round_trip():
    prompt = PREFIX + HEADER + STMT
    header, stmt = split_prompt(prompt)
    comp = PROOF + "\n```"
    r = Rollout("t1", stmt, prompt, comp, header=header)
    code, off = build_code(r, proof_text(comp))
    assert code[off:] == PROOF + "\n" and code[:off].endswith(STMT)


def test_config_default_keeps_digest():
    j = TrainConfig(run_dir="/tmp/x").to_json()
    assert all(k not in j for k in ("total_steps", "lr_schedule", "drop_uniform", "init_adapter"))
