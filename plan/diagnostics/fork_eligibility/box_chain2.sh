#!/bin/bash
# On arl-a100, after the lr 1e-5 all-linear check showed no movement: 30 steps of PVRL with all-linear LoRA at
# lr 1e-4, then the 30-step smoke of our fork method and a 3-step random-fork smoke at the same lr.
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/fork
python -m pytest -q -p no:cacheprovider plan/tests/test_fork.py common/tests/test_fork_phase.py > $O/selftest.log 2>&1 || exit 1
export ARL_LEAN_WORKERS=10 OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash common/launch/supervise.sh common/configs/pvrl_alllin.json /data/runs/pvrl_alllin_lr1e4 --max_steps 30 \
  --set timeout_calib=0.134 lr=1e-4
bash common/launch/supervise.sh common/configs/ours.json /data/runs/smoke_ours --max_steps 30 \
  --set timeout_calib=0.134 lr=1e-4
bash common/launch/supervise.sh common/configs/ours_randfork.json /data/runs/smoke_randfork --max_steps 3 \
  --set timeout_calib=0.134 lr=1e-4
touch $O/CHAIN2_DONE
