#!/bin/bash
# Ladder (c) checks after the clean smoke run: stale-policy test (lr 1e-3, 5 steps), resume test
# (6 steps, then resume to 8; compare with the uninterrupted smoke), sign test (8 prompts, lr 1e-4).
set -e
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/ladder_a
R=/data/runs
export ARL_LEAN_WORKERS=10 OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [ ! -e $O/DONE2 ]; do sleep 30; done
T="python -m common.trainer --config common/configs/pvrl.json"
rm -rf $R/smoke_stale $R/smoke_resume $R/smoke_sign
$T --run_dir $R/smoke_stale --max_steps 5 --set lr=1e-3 > /data/logs/smoke_stale.log 2>&1
$T --run_dir $R/smoke_resume --max_steps 6 --set ckpt_every=10 > /data/logs/smoke_resume.log 2>&1
$T --run_dir $R/smoke_resume --max_steps 8 --set ckpt_every=10 >> /data/logs/smoke_resume.log 2>&1
python -m common.pick_prompts --train /data/datasets/train_10k.jsonl --samples $O/train500.jsonl.gz \
  --results $O/train500_results.jsonl.gz --rate 0.25 0.5 --k 8 --out /data/datasets/sign8.jsonl
$T --run_dir $R/smoke_sign --max_steps 30 --set lr=1e-4 prompts_per_step=8 epochs=30 \
  train_data='"/data/datasets/sign8.jsonl"' > /data/logs/smoke_sign.log 2>&1
echo DONE > $O/DONE3
