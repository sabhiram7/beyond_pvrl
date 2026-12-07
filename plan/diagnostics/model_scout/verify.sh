#!/bin/bash
# Runs on vivi: verifies one benchmark's samples against the shared Lean pool on arl-cpu2 through a local
# forward (60 s, chunk 1000), then prints bands and pass@k next to STP base. The forward must already be up.
#   verify.sh <work_dir> <minif2f|proofnet> <n_problems>
set -u
W=$1; B=$2; N=$3
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=$W/repo ARL_LEAN_SERVER=127.0.0.1:50055 ARL_LEAN_LOCAL_WORKERS=0
cd "$W/repo"
python -m common.eval_verify --timeout 60 --chunk 1000 --samples "$W/dsp2_$B.jsonl.gz" \
  --out "$W/verify_dsp2_$B.jsonl.gz" --problems "$N" || exit 1
D=/data3/venkatavks/arl_outputs/8x/outputs/eval
python -m plan.diagnostics.model_scout.bands --problems "$N" stp=$D/base_$B.jsonl.gz:$D/verify_base.jsonl \
  dsp2=$W/dsp2_$B.jsonl.gz:$W/verify_dsp2_$B.jsonl.gz
