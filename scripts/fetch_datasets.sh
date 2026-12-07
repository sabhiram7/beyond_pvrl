#!/bin/bash
# Fetches the eval sets into /data/datasets: DeepSeek-Prover-V1.5's MiniF2F and ProofNet jsonl (the files PVRL
# evaluates on, used by every reported number, md5 b205d425… and 75ad2aff…) into ds/, and the STP repo's
# MiniF2F/ProofNet files into stp_assets/ (used by the contamination and leakage checks).
set -e
D=/data/datasets
mkdir -p $D/ds $D/stp_assets
for f in minif2f proofnet; do
  curl -sSfL https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Prover-V1.5/main/datasets/$f.jsonl -o $D/ds/$f.jsonl
done
B=https://raw.githubusercontent.com/kfdong/STP/2b5fe8b6dbc51afae00cba0a06e253270d7f04d4/assets/data/test
curl -sSfL $B/miniF2F_lean.json -o $D/stp_assets/miniF2F_lean.json
curl -sSfL $B/proofnet.jsonl -o $D/stp_assets/proofnet.jsonl
