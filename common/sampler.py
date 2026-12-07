"""vLLM sampling from token-id prompts, optionally through a LoRA adapter on disk.

Each prompt is submitted once with n samples, so the n samples are distinct draws; the seed is per
prompt so resumed runs redraw the same samples. A fresh LoRA id is used for every new adapter path,
because vLLM caches adapters by id and would otherwise keep serving the old weights.
"""
from __future__ import annotations

from dataclasses import dataclass

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest


@dataclass
class Sample:
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str


class Sampler:
    def __init__(self, model_path: str, gpu_memory_utilization: float, max_model_len: int = 2048,
                 lora_rank: int | None = 64, seed: int = 0, sleep_mode: bool = False):
        kwargs = dict(enable_lora=True, max_lora_rank=lora_rank, max_loras=1) if lora_rank else {}
        if sleep_mode:
            kwargs["enable_sleep_mode"] = True
        self.llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, enable_prefix_caching=True, seed=seed,
                       logprobs_mode="processed_logprobs", **kwargs)
        self._lora_ids: dict[str, int] = {}

    def sleep(self):
        """Weights to CPU, KV cache dropped: frees the GPU for training (needs sleep_mode)."""
        self.llm.sleep(level=1)

    def wake(self):
        self.llm.wake_up()

    def lora(self, path: str | None) -> LoRARequest | None:
        if path is None:
            return None
        if path not in self._lora_ids:
            self._lora_ids[path] = len(self._lora_ids) + 1
        return LoRARequest(f"adapter_{self._lora_ids[path]}", self._lora_ids[path], path)

    def generate(self, prompt_ids: list[list[int]], n, temperature: float, top_p: float, max_tokens,
                 seeds: list[int], adapter: str | None = None, logprobs: bool = True) -> list[list[Sample]]:
        """n and max_tokens are each one int for every prompt or a list with one value per prompt."""
        budgets = max_tokens if isinstance(max_tokens, list) else [max_tokens] * len(seeds)
        ns = n if isinstance(n, list) else [n] * len(seeds)
        params = [SamplingParams(n=k, temperature=temperature, top_p=top_p, max_tokens=b, seed=s,
                                 logprobs=0 if logprobs else None) for s, b, k in zip(seeds, budgets, ns)]
        prompts = [TokensPrompt(prompt_token_ids=p) for p in prompt_ids]
        outs = self.llm.generate(prompts, params, lora_request=self.lora(adapter), use_tqdm=False)
        return [[_sample(c, logprobs) for c in o.outputs] for o in outs]


def _sample(c, want_logprobs: bool) -> Sample:
    ids = list(c.token_ids)
    lps = [float(d[t].logprob) for t, d in zip(ids, c.logprobs)] if (want_logprobs and c.logprobs) else []
    return Sample(ids, lps, c.finish_reason or "")
