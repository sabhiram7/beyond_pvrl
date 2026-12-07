# Beyond PVRL: Reinforcement Learning for Lean 4 Theorem Proving

**Hard prompts, tree-shaped PVRL credit and certified forks**

*Advanced RL course project, IISc Bangalore* · Dattabashvant Ghadiyaram, Varshith Kada, Abhiram Siripuru

![Lean 4](https://img.shields.io/badge/Lean-4.9.0--rc1-blue) ![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C) ![vLLM](https://img.shields.io/badge/vLLM-0.11-green) ![PEFT](https://img.shields.io/badge/LoRA-PEFT-orange)

## TL;DR

We RL fine-tune a 7B Lean 4 whole-proof prover, starting from PVRL (Kim & Yun, ICLR 2026), and change three
things: **which problems** it trains on, **how Lean's per-tactic verdicts become credit** when a proof is a tree
rather than a list, and **how a failed proof with a sound plan gets a second chance**. Share of 64 samples per
problem that Lean verifies:

| model | MiniF2F-test | ProofNet-test |
|---|---|---|
| base (`STP_model_Lean_0320`) | 41.71 | 8.43 |
| PVRL (our run) | 43.14 | 9.51 |
| **ours** | **44.02** | **9.74** |

Ours vs base, paired 95% CI over problems: MiniF2F +2.31 [+1.41, +3.29], ProofNet +1.32 [+0.61, +2.09].
Slides: [`docs/beyond_pvrl_slides.pptx`](docs/beyond_pvrl_slides.pptx).

| idea | what it does | code |
|---|---|---|
| **Hard prompts** | Train only where GRPO has a gradient: problems the base solves sometimes but rarely (pass rate 0.03–0.35), with benchmark look-alikes removed | `hard/` |
| **Tree-PVRL** | Blame a Lean error only on the proof block Lean actually skipped, not on every later tactic | `pvrl/tree_credit.py`, `plan/layout.py`, `plan/attribution.py` |
| **Certified forks** | If a failed proof's sorry-skeleton still closes the goal, restart the policy at the failed claim and credit the plan by what the policy can finish | `plan/fork.py`, `plan/skeleton.py`, `common/fork_phase.py` |

## Overview

RL fine-tuning of a 7B whole-proof prover, `kfdong/STP_model_Lean_0320`, for Lean 4 (4.9.0-rc1, Mathlib fork
`xinhjBrant/mathlib4@2f65ba7`). The starting point and baseline is PVRL: Kim & Yun, *Process-Verified Reinforcement
Learning for Theorem Proving via Lean*, ICLR 2026, which parses a proof into a linear tactic sequence, lets Lean mark
the locally sound tactics and the first failing one, and adds that tactic-level credit to a group-relative policy
objective. Our method keeps PVRL's objective and changes three things: which prompts it trains on, how Lean's
per-tactic verdicts are spread over a proof that is a tree rather than a list, and how a failed rollout whose plan is
sound gets a second chance. We compare three models: the base, PVRL as we ran it, and ours.

## Method

**Hard prompts.** PVRL trains on 10k prompts drawn uniformly from STP's training set. The base is bimodal on them: it
solves a problem often or almost never, so in our PVRL run a large share of groups were all-pass or all-fail, and such
groups carry no outcome advantage. The hard set keeps prompts the base solves sometimes but rarely: 3,411 prompts,
96% of them STP prompts whose pass rate, pooled over 33 training samples on the 10k prompts, was 0.03–0.35, plus 135
Lean Workbook prompts the base solved 1–3 times in 8 in a fresh screen and a few ProofNet-valid, Compfiles and
known-true Workbook rows. Statements that repeat a MiniF2F-test or ProofNet-test problem under any of six rules
(normalised statement, goal, hypotheses, name, numerals, token shingles) are removed (180), as are statements with
contradictory hypotheses, found by replaying a passing proof against a `False` goal. MiniF2F-valid never enters
training. Training uses a 60 s Lean timeout, since many hard-prompt proofs that pass at 60 s time out at 15 s. Code:
`hard/`.

**Tree-shaped PVRL credit.** PVRL scores each tactic φ ∈ {1, d₁, d₂} and adds φ − mean(g) on the tactic's first
token to the outcome advantage. Its first-error rule marks every tactic after the first error as failed, but a Lean
proof is a tree of blocks (`have … := by` bodies, `suffices`, bullets, `case` and `match` arms). Lean recovers from
an error inside such a block and keeps running the enclosing sequence, so later sibling tactics did run and can be
sound. Tree-PVRL keeps PVRL's tactics, scores, span-containment attribution, outcome term and first-token placement,
and changes only which tactics get d₂. It parses the proof into its block tree (`plan/layout.py`) and places each
Lean error in it (`plan/attribution.py`). An error then marks the tactic that threw it and what Lean skipped because
of it: the rest of the innermost enclosing block that recovers, or the rest of the proof when no such block encloses
it. With no nested blocks it reduces to PVRL exactly, and for a failed proof every token's advantage stays ≤ 0, so the
dense terms only order failures among themselves. Implementation: `pvrl/tree_credit.py`
(`credit: "pvrl.tree_credit:factory"`), tested against PVRL on flat proofs and against the real REPL in
`pvrl/tests/test_tree_credit*.py`. The Lean recovery behaviour it relies on is pinned by
`plan/tests/lean/test_lean_semantics.py`. `plan/credit.py` holds a plan-soundness credit function that the final
config does not use; `plan/fork.py` needs its Lean-request plumbing.

**Certified forks.** An all-fail group gives no outcome signal, even when a rollout's plan was right and only one
sub-proof failed. For up to 2 failed rollouts per group that state a claim they did not prove, we compile the
sorry-skeleton: every claim's proof is replaced by `sorry`. If the skeleton closes the goal, the plan is certified
sufficient. The first certified rollout of the group is cut at the start of its first unproved claim's proof, and
m = 4 continuations are sampled from that prefix through the current policy. The 4 siblings are credited as one
group by the run's credit function (tree-PVRL), with the given prefix masked out of the loss. The parent's prefix
tokens get w · max(0, V − mean(g)), where V is the siblings' pass rate, so a plan the policy can finish is rewarded
even when its own rollout failed. A forked parent stays in training even when its group is uniform, since its prefix
carries that term. Code: `plan/fork.py`, `common/fork_phase.py`, `plan/skeleton.py`.

**Recipe.** `common/configs/final_tree_fork.json`: G = 8 samples × 12 prompts per step on the hard set, 60 s Lean
timeout, LoRA r64 on all linear layers, lr 1e-4 constant with a cosine tail over the last 10% of a 1,200-step
schedule, stopped at step 600, `pvrl.tree_credit` as the credit, certified forks (m = 4, at most 2 skeleton checks per
group, positive prefix value, w = 1). It uses `drop_zero`: a group is dropped only when every token advantage is
zero, so all-fail groups whose failures tree-PVRL ranks still train.

The PVRL baseline uses PVRL's linear credit (`pvrl/credit.py`) with `common/configs/pvrl.json`.

## Layout

| path | what |
|---|---|
| `common/` | trainer, policy loss and advantages, sampler (vLLM) and policy (PEFT LoRA), Lean verifier pool and client, eval generation and verification, scoring and comparison, configs |
| `plan/` | proof block tree (lexer, layout, claims), error attribution, sorry-skeletons, forks |
| `pvrl/` | PVRL's linear tactic segmentation and credit (baseline) and tree-PVRL (`tree_credit.py`) |
| `hard/` | hard-set construction |
| `verifier/` | standalone strict verifier used by `scripts/verifier_checks.py` |
| `scripts/` | `train.sh`, `eval.sh`, dataset and model download, verifier sanity checks |
| `setup/` | environment install (`install.sh`, `env.sh`, pinned `requirements.lock`) |
| `results/` | the result table (no weights, samples or logs) |

## Running

Everything runs on one machine with one GPU and as many CPUs as possible, since Lean sets the step time. On an 80 GB
A100 the sampler and policy share the card; on a 32 GB card add `--set swap_gpu=true` (they take turns). See
`setup/README.md`.

    bash setup/install.sh && source /data/env.sh
    python scripts/verifier_checks.py

**Data.** The 10k uniform STP prompts, then the hard set. The hard set's STP part uses per-prompt pass rates pooled
from training rollouts on the 10k prompts (`<runs>/*/rollouts/step_*.jsonl.gz`, as written by the trainer):

    python -m common.prepare_train --out /data/datasets/train_10k.jsonl
    cd /data/datasets
    python -m hard.pooled_rates --runs <runs> --out pooled.jsonl
    python -m hard.build_candidates --data_dir src --ds ds --stp stp_assets --train train_10k.jsonl --out candidates.jsonl
    python -m hard.pick_screen --cand candidates.jsonl --out screen.jsonl --n 12000
    python -m hard.screen_gen --screen screen.jsonl --out screen_samples.jsonl.gz --n 8 --model /data/models/STP_model_Lean_0320
    python -m hard.screen_verify --samples screen_samples.jsonl.gz --screen screen.jsonl --out verdicts.jsonl
    python -m hard.build_set --verdicts verdicts.jsonl --screen screen.jsonl --samples screen_samples.jsonl.gz \
        --pooled pooled.jsonl --train10k train_10k.jsonl --ds ds --stp stp_assets --out_dir hard
    python -m hard.check_set --set hard/train_hard.jsonl --ds ds --stp stp_assets

`src/` holds the Lean Workbook files (`internlm/Lean-Workbook`, Apache-2.0) and a Compfiles clone
(`dwrensha/compfiles`). The final config reads `/data/datasets/train_hard.jsonl`, the PVRL config
`/data/datasets/train_10k.jsonl`.

**Train.** Rerunning the same command resumes from the last checkpoint.

    scripts/train.sh common/configs/final_tree_fork.json /data/runs/final_s0 --max_steps 600   # ours
    scripts/train.sh common/configs/pvrl.json /data/runs/pvrl_s0                               # PVRL, 416 steps

Ours stops at step 600 of a 1,200-step schedule (`--max_steps 600`), before the cosine tail starts.

**Evaluate and compare.** MiniF2F-test and ProofNet-test, E1 prompts, n = 64, T = 1.0, top-p 0.95, seed 11, strict
verification at 60 s:

    scripts/eval.sh base
    scripts/eval.sh pvrl /data/runs/pvrl_s0/adapters/step_00416
    scripts/eval.sh ours /data/runs/final_s0/adapters/step_00600
    python -m common.compare /data/outputs/eval     # score table, ours - base and ours - PVRL with 95% CIs

Verify every model in a comparison on the same machine: Lean's 60 s limit is wall-clock, so a slower or busier pool
fails more slow proofs.

**Tests.** `python -m pytest -q common pvrl plan hard` runs without Lean or a GPU. The Lean-backed tests need the
Mathlib build: `ARL_LEAN=1 PLAN_VERIFIER=common.verifier:make_verifier ARL_LEAN_WORKERS=4 python -m pytest -q common
pvrl plan hard`. `ARL_TOKENIZER=/data/models/STP_model_Lean_0320` adds the tokenizer round-trip tests.

## Results

Score = share of the 64 samples per problem that Lean verifies (strict: no `sorry`/`admit`/banned tactics, only the
three standard axioms, 60 s), averaged over problems. MiniF2F-test 244 problems, ProofNet-test 186 statements. E1
prompts (DeepSeek-Prover-V1.5 jsonl, the files PVRL evaluates on), T = 1.0, top-p 0.95, 1,024 tokens.

| model | MiniF2F | ProofNet |
|---|---|---|
| base (`STP_model_Lean_0320`) | 41.71 | 8.43 |
| PVRL | 43.14 | 9.51 |
| **ours** (hard prompts + tree-PVRL + certified forks) | **44.02** | **9.74** |

Paired bootstrap 95% CI over problems: ours vs base MiniF2F +2.31 [+1.41, +3.29], ProofNet +1.32 [+0.61, +2.09]; ours vs PVRL MiniF2F +0.88 [+0.06, +1.73], ProofNet +0.24 [-0.36, +0.79].

**Deviations from PVRL's protocol.** LoRA r64 on all linear layers at lr 1e-4 for both PVRL and ours (the paper uses
q,v at 1e-5). n = 64 samples per problem, and a 60 s eval timeout, which PVRL does not state. Training samples at
T = 0.9 / top-p 1.0. PVRL is trained on the 10k uniform STP prompts with G = 4 × 24, 416 steps and a 15 s Lean
timeout; ours as in Method.

## References

- Kim & Yun, *Process-Verified Reinforcement Learning for Theorem Proving via Lean*, ICLR 2026 (PVRL; not
  redistributed here).
- STP base model and training prompts: `kfdong/STP_model_Lean_0320`, `kfdong/STP_Lean_0320` (Hugging Face).
- Eval files: DeepSeek-Prover-V1.5 `datasets/minif2f.jsonl` and `datasets/proofnet.jsonl`
  (github.com/deepseek-ai/DeepSeek-Prover-V1.5).
- Lean Workbook, arXiv 2406.03847; Compfiles, github.com/dwrensha/compfiles; miniF2F, arXiv 2109.00110.
