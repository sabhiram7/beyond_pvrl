#!/bin/bash
# After ladder_a.sh: training-prompt pass rate, clean re-verification of timeouts, the allTactics
# overhead check, the timeout-calibration set, then a clean 20-step PVRL smoke run (ladder c/d).
set -e
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/ladder_a
export ARL_LEAN_WORKERS=10
while [ ! -e $O/DONE ]; do sleep 30; done
python -m common.eval_verify --samples $O/train500.jsonl.gz --out $O/train500_results.jsonl.gz --problems 500 > $O/train500_summary.txt
python -m common.eval_verify --retry_timeouts --samples $O/main_minif2f_E1.jsonl.gz --out $O/main_results.jsonl.gz --problems 244 > $O/main_minif2f_summary_clean.txt
python -m common.eval_verify --retry_timeouts --samples $O/main_proofnet_E1.jsonl.gz --out $O/main_results.jsonl.gz --problems 186 > $O/main_proofnet_summary_clean.txt
python -m common.ladder_a0 overhead --samples $O/main_minif2f_E1.jsonl.gz --n 600 > $O/overhead.json
python -m common.ladder_a0 calib --results $O/main_results.jsonl.gz --samples $O/main_minif2f_E1.jsonl.gz --out $O/calib.jsonl > $O/calib_build.json
python -m common.ladder_a0 calibrate --calib $O/calib.jsonl > $O/calib_1x_idle.json
rm -rf /data/runs/smoke_pvrl
OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m common.trainer --config common/configs/pvrl.json \
  --run_dir /data/runs/smoke_pvrl --max_steps 20 --set ckpt_every=10 > /data/logs/smoke_pvrl.log 2>&1
echo DONE > $O/DONE2
