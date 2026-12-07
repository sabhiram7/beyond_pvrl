#!/bin/bash
# Runs on vivi after the unlikeliness TTRL run: waits for watch_8x.sh's verified final pull of arl-unl, copies the
# final adapter to $O/adapters, verifies the n=64 MiniF2F/ProofNet samples strict at 60 s through vivi's pool and a
# forward to arl-cpu2, and scores MiniF2F against base, strategy step 200 and ttrl_s200, ProofNet against base and ttrl_s200.
#   setsid nohup bash common/launch/unl_final_verify.sh > $O/final_verify.log 2>&1 &
set -u
P=/data3/venkatavks/arl_outputs/unlikely
O=/data3/venkatavks/arl_outputs/ttrl_unl
T=/data3/venkatavks/arl_outputs/ttrl
E8=/data3/venkatavks/arl_outputs/8x/outputs/eval
S2=/data3/venkatavks/arl_outputs/strategy
mkdir -p $O/adapters
until grep -q "final pull verified" $HOME/logs/watch_arl-unl.log && [ -s $P/outputs/unl_proofnet.jsonl.gz ]; do sleep 60; done
echo "$(date '+%F %T') pull verified"
AD=$(cat $P/outputs/UNL_ADAPTER); N=$(basename $AD)
mkdir -p $O/adapters/ttrl_unlikely_s200_$N
cp $P/runs/ttrl_unlikely_s200/ckpt/$N/adapter_* $O/adapters/ttrl_unlikely_s200_$N/
(cd $P && sha256sum runs/ttrl_unlikely_s200/ckpt/$N/adapter_*) | sed "s#runs/ttrl_unlikely_s200/ckpt/$N/#$O/adapters/ttrl_unlikely_s200_$N/#" | sha256sum -c --quiet || exit 1
for ds in minif2f proofnet; do cp $P/outputs/unl_$ds.jsonl.gz $O/; done
echo $AD > $O/ADAPTER
cd /data3/venkatavks/arl_tmp/ttrl/ARL_Project && . ../../env.sh && export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=
ss -ltn | grep -q :50059 || ssh -f -N -F $HOME/.brev/ssh_config -o ControlPath=none -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:50059:127.0.0.1:50051 arl-cpu2
printf "127.0.0.1:50061 4\n127.0.0.1:50059 6\n" > $O/backends.txt
export ARL_LEAN_BACKENDS_FILE=$O/backends.txt
for ds in minif2f proofnet; do
  n=244; [ $ds = proofnet ] && n=186
  python -m common.eval_verify --timeout 60 --chunk 1000 --samples $O/unl_$ds.jsonl.gz --out $O/verify_unl_$ds.jsonl \
    --problems $n > $O/verify_$ds.log 2>&1
  echo "$(date '+%F %T') verified $ds"
done
python -m plan.diagnostics.ttrl.final_eval --problems 244 --new $O/unl_minif2f.jsonl.gz --new_verify $O/verify_unl_minif2f.jsonl \
  --ref base=$E8/base_minif2f.jsonl.gz:$E8/verify_base.jsonl \
  --ref s200=$S2/step_00200_minif2f.jsonl.gz:$S2/verify_step_00200_a.jsonl,$S2/verify_step_00200_b.jsonl \
  --ref ttrl=$T/ttrl_minif2f.jsonl.gz:$T/verify_ttrl_minif2f.jsonl > $O/score_minif2f.json
python -m plan.diagnostics.ttrl.final_eval --problems 186 --new $O/unl_proofnet.jsonl.gz --new_verify $O/verify_unl_proofnet.jsonl \
  --ref base=$E8/base_proofnet.jsonl.gz:$E8/verify_base.jsonl \
  --ref ttrl=$T/ttrl_proofnet.jsonl.gz:$T/verify_ttrl_proofnet.jsonl > $O/score_proofnet.json
touch $O/FINAL_DONE
