#!/bin/bash
# Runs on vivi after the held-out unlikeliness run: waits for watch_8x.sh's verified final pull of arl-unl2, copies the
# step-600 adapter to $O/adapters (sha256-checked), verifies the n=64 MiniF2F/ProofNet samples strict at 60 s on the
# vivi pool :50071, and scores both against the re-verified base and rare_s1 step 600 (hard/eval/verify_vivi.jsonl).
#   setsid nohup bash common/launch/hard_unl/final_verify.sh > $O/final_verify.log 2>&1 &
set -u
O=/data3/venkatavks/arl_outputs/hard_unl
H=/data3/venkatavks/arl_outputs/hard/eval
until grep -q "final pull verified" $HOME/logs/watch_arl-unl2.log && [ -s $O/outputs/hu_proofnet.jsonl.gz ]; do sleep 60; done
echo "$(date '+%F %T') pull verified"
R=runs/rare_unlikely_s1/ckpt/step_00600; A=$O/adapters/rare_unlikely_s1_step00600
mkdir -p $A && cp $O/$R/adapter_* $A/
(cd $O && sha256sum $R/adapter_*) | sed "s#$R/#$A/#" | sha256sum -c --quiet || exit 1
cd /data3/venkatavks/arl_tmp/ttrl/ARL_Project && . ../../env.sh && export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=
printf "127.0.0.1:50071 5\n" > $O/backends.txt
export ARL_LEAN_BACKENDS_FILE=$O/backends.txt
for ds in minif2f proofnet; do
  n=244; [ $ds = proofnet ] && n=186
  python -m common.eval_verify --timeout 60 --chunk 1000 --samples $O/outputs/hu_$ds.jsonl.gz --out $O/verify_hu_$ds.jsonl \
    --problems $n > $O/verify_$ds.log 2>&1
  echo "$(date '+%F %T') verified $ds"
done
for ds in minif2f proofnet; do
  n=244; [ $ds = proofnet ] && n=186
  python -m plan.diagnostics.ttrl.final_eval --problems $n --new $O/outputs/hu_$ds.jsonl.gz --new_verify $O/verify_hu_$ds.jsonl \
    --ref base=$H/base_$ds.jsonl.gz:$H/verify_vivi.jsonl \
    --ref rare_s1=$H/rare_s1_step00600_$ds.jsonl.gz:$H/verify_vivi.jsonl > $O/score_$ds.json
done
touch $O/FINAL_DONE
