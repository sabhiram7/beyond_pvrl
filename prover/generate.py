"""Samples whole proofs from a model with vLLM, using that model's prompt format."""
from vllm import LLM, SamplingParams

from verifier.config import HEADER

from . import prompts

MODELS = {
    "stp": ("/data/models/STP_model_Lean_0320", prompts.stp_prompt, False),
    "goedel": ("/data/models/Goedel-Prover-SFT", prompts.goedel_prompt, False),
    "dsv2": ("/data/models/DeepSeek-Prover-V2-7B", prompts.deepseek_v2_chat, True),
}


def load(key, max_len=4096):
    path, _, _ = MODELS[key]
    return LLM(model=path, dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=0.85)


def sampling(n, max_tokens=1024):
    return SamplingParams(n=n, temperature=1.0, top_p=0.95, max_tokens=max_tokens, stop=["```"])


def sample_codes(llm, key, statements, n, max_tokens=1024):
    _, make, chat = MODELS[key]
    params = sampling(n, max_tokens)
    if chat:
        convs = [make(HEADER, s) for s in statements]
        outs = llm.chat(convs, SamplingParams(n=n, temperature=1.0, top_p=0.95, max_tokens=max_tokens))
        return [[_chat_code(o.text) for o in out.outputs] for out in outs]
    outs = llm.generate([make(HEADER, s) for s in statements], params)
    return [[prompts.continuation_to_code(s, o.text) for o in out.outputs] for s, out in zip(statements, outs)]


def _chat_code(answer):
    code = prompts.chat_answer_to_code(answer)
    return prompts.strip_header(code, HEADER)
