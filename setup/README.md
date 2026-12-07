# Setup

Everything lives under `/data` on one GPU machine. On an A100 80 GB vLLM and the all-linear r64 LoRA policy share the
card; on a 32 GB card they do not fit together, and `--set swap_gpu=true` makes them take turns (`common/gpu_swap.py`).
Clone this repo to `/data/ARL_Project` (or set `ARL_ROOT`), then:

    bash setup/install.sh      # elan + Lean 4.9.0-rc1, Mathlib fork, venv, eval sets, STP model
    source /data/env.sh
    python scripts/verifier_checks.py   # a good proof passes; sorry, a custom axiom, native_decide, a wrong proof fail

Pinned versions:

- Lean 4.9.0-rc1 with the Mathlib fork `xinhjBrant/mathlib4@2f65ba7` (the DeepSeek-Prover / STP environment).
- The REPL is LeanInteract's v1.3.19 backport for Lean 4.9.0-rc1.
- Python packages in `requirements.lock` (torch 2.8.0+cu128, vllm 0.11.0, transformers 4.57.6, peft 0.17.1). The
  machine this ran on had driver 565 / CUDA 12.7, where torch 2.9+/cu13 wheels do not run.

The verifier passes a proof only if it compiles against the given statement, contains no `sorry`, `admit` or other
banned tactic, and `#print axioms` lists only `propext`, `Classical.choice` and `Quot.sound` (`common/judge.py`;
`verifier/` is the same check as a standalone package, used by `verifier_checks.py`).

Timing on a 12-CPU A100 machine (2026-11-04): about 1.5 h in total. The Mathlib build from source (53 min, no cache
hit for this fork) is the critical path; the Python env (~12 min) and model download (~2 min) run in its shadow.

Verifier throughput (STP samples, 15 s timeout): 1 worker 0.33 proofs/s, 4 workers 1.21, 12 workers 1.90. Each REPL
holds about 4 GB RSS, most of it shared Mathlib pages, so CPU rather than RAM is the limit. At the 60 s training
timeout a hard rollout costs about 10 CPU-seconds, so Lean, not the GPU, sets the step time; give the pool as many
CPUs as the machine has (`ARL_LEAN_WORKERS`).
