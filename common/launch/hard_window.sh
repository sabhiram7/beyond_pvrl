#!/bin/bash
# The hard-prompt run on a 2x box, after box_setup: window_8x.sh with its bounds set for a small box. REPLs on one
# header hold about 1 GB private, so LEAN_GB=2 rather than 6. Eval only generates here; ProofNet's 17+ headers and the
# final verdicts go to vivi. ARMS picks the arms file: one seed per 1x box (arms_hard_s0.txt, arms_hard_s1.txt).
# The base eval is skipped: vivi re-verifies the 8x base samples. EVAL_FMT or /data/EVAL_FMT (E1, E1nonl) sets the final eval format, read when the eval starts.
# banned is skipped because that rule counts each rollout twice.
# Lean from vivi: ARL_LEAN_SERVER=127.0.0.1:50051 (reverse tunnel from vivi), plus ARL_LEAN_LOCAL_WORKERS and
# ARL_LEAN_LOCAL_FRAC to split each batch with a pool on the box.
#   cd /data/ARL_Project && setsid nohup bash common/launch/hard_window.sh > /dev/null 2>&1 &
export LEAN_GB=${LEAN_GB:-2} LEAN_MIN=${LEAN_MIN:-20} ARM_RAM_GB=${ARM_RAM_GB:-30} SKIP_SELFTEST=${SKIP_SELFTEST:-0}
export SELFTEST_WORKERS=${SELFTEST_WORKERS:-8}
export EVAL_N=${EVAL_N:-64} EVAL_GEN_ONLY=1 SKIP_BASE_EVAL=1 ARL_ABORT_SKIP=${ARL_ABORT_SKIP:-banned} ARL_MAX_ENVS=2 ARL_RECYCLE_AFTER=100
exec bash common/launch/window_8x.sh "${ARMS:-common/launch/arms_hard.txt}"
