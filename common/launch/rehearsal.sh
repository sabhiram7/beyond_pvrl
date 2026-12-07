#!/bin/bash
# Waits for the ladder chains, gates on common.ladder_check, then runs the full PVRL rehearsal
# (416 steps, paper settings) on the 1x box under the supervisor. Writes REHEARSAL_BLOCKED if a check fails.
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/ladder_a
while [ ! -e $O/DONE4 ]; do sleep 30; done
python -m common.ladder_check > $O/ladder_check.json 2>&1 || { touch $O/REHEARSAL_BLOCKED; exit 1; }
export ARL_LEAN_WORKERS=10 OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash common/launch/supervise.sh common/configs/pvrl.json /data/runs/rehearsal_pvrl_s0 --set timeout_calib=0.134
