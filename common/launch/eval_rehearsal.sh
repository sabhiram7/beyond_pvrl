#!/bin/bash
# Generates eval samples (n=32, E1, MiniF2F-test + ProofNet-test) for the base model and the rehearsal's
# final adapter with identical code and seeds. Verification runs elsewhere (vivi), not here.
set -e
source /data/env.sh
cd /data/ARL_Project
E=/data/outputs/eval_rehearsal
D=/data/datasets/ds
AD=/data/runs/rehearsal_pvrl_s0/adapters/step_00416
mkdir -p $E
for ds in minif2f proofnet; do
  python -m common.eval_generate --data $D/$ds.jsonl --split test --fmt E1 --n 32 --seed 11 --out $E/base_$ds.jsonl.gz
  python -m common.eval_generate --data $D/$ds.jsonl --split test --fmt E1 --n 32 --seed 11 --adapter $AD --out $E/pvrl416_$ds.jsonl.gz
done
echo DONE > $E/DONE
