#!/bin/bash
# Diagnostic after ladder_c: how much of the base-model gap to PVRL's 55.9 is the eval timeout.
# Re-verifies the samples that timed out at 15 s with 60 s, on a copy of the 15 s cache.
set -e
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/ladder_a
export ARL_LEAN_WORKERS=10
while [ ! -e $O/DONE3 ]; do sleep 30; done
cp $O/main_results.jsonl.gz $O/main_results_60s.jsonl.gz
python -m common.eval_verify --retry_timeouts --timeout 60 --samples $O/main_minif2f_E1.jsonl.gz --out $O/main_results_60s.jsonl.gz --problems 244 > $O/main_minif2f_summary_60s.txt
python -m common.eval_verify --retry_timeouts --timeout 60 --samples $O/main_proofnet_E1.jsonl.gz --out $O/main_results_60s.jsonl.gz --problems 186 > $O/main_proofnet_summary_60s.txt
echo DONE > $O/DONE4
