#!/bin/bash
# Runs on the box: DeepSeek-Prover-V2-7B non-CoT, n=64, on MiniF2F-test then ProofNet-test. Skips finished files.
#   chain_generate.sh <out_dir>
set -u
O=$1
source /data/env.sh
cd /data/ARL_Project
mkdir -p "$O"
for b in minif2f proofnet; do
  out=$O/dsp2_$b.jsonl.gz
  [ -s "$out" ] && continue
  python -m plan.diagnostics.model_scout.gen_dsp2 --data /data/datasets/ds/$b.jsonl --n 64 --seed 0 \
    --out "$out.tmp.gz" && mv "$out.tmp.gz" "$out" || exit 1
done
touch "$O/GEN_DONE"
