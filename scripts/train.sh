#!/bin/bash
# Trains one run on one GPU with a local Lean pool. Running the same command again resumes from the run's latest
# checkpoint (the trainer refuses to resume if a setting that changes the training math differs). Lean settings
# match the reported runs: REPLs recycled every 100 proofs, at most 2 headers per REPL. Two abort rules are off:
# `banned` counts each rejected rollout twice, and `reward_at_100` fires on noise.
# ARL_LEAN_WORKERS sets the pool size (default: all CPUs but two). On a card under ~48 GB add --set swap_gpu=true.
#   scripts/train.sh <config.json> <run_dir> [trainer args, e.g. --max_steps 600 or --set seed=1]
set -u
CFG=${1:?config}; RUN=${2:?run_dir}; shift 2
export ARL_ABORT_SKIP=${ARL_ABORT_SKIP:-banned,reward_at_100} ARL_RECYCLE_AFTER=${ARL_RECYCLE_AFTER:-100}
export ARL_MAX_ENVS=${ARL_MAX_ENVS:-2}
mkdir -p "$RUN"
python -m common.trainer --config "$CFG" --run_dir "$RUN" "$@" 2>&1 | tee -a "$RUN/train.log"
exit "${PIPESTATUS[0]}"
