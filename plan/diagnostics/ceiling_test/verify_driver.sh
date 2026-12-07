#!/bin/bash
# Runs on vivi: verifies the ceiling samples with a fixed share of the 24 Lean workers.
# Never time-limit eval_verify: killing it orphans its REPLs, which spin forever and eat the cap.
# Small chunks so progress is saved often. Resumable: eval_verify skips codes already in the output.
T=/data3/venkatavks/arl_tmp/ceiling_test
source /data3/venkatavks/arl_tmp/env.sh
cd /data3/venkatavks/arl_tmp/ARL_Project
while [ ! -e $T/GEN_ALL_VERIFIED ]; do
  echo "$(date +%T) workers ${1:-20}"
  ARL_LEAN_WORKERS=${1:-20} python -m common.eval_verify --timeout 60 --chunk 500 --verify_only \
    --samples $T/samples/*.jsonl.gz --out $T/verify_ceiling.jsonl --problems 244 \
    && touch $T/GEN_ALL_VERIFIED
  sleep 30
done
echo "$(date +%T) done"
