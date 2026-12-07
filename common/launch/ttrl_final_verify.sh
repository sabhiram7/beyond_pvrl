#!/bin/bash
# Runs on vivi after the TTRL run: pulls the final model's n=64 MiniF2F/ProofNet samples from arl-ttrl as soon as
# they exist, verifies them strict at 60 s through the Lean pools listed in $BACKENDS (vivi's pool and a forward to
# arl-cpu2), and scores MiniF2F against base and the strategy step-200 model, ProofNet against base.
#   setsid nohup bash common/launch/ttrl_final_verify.sh > $O/final_verify.log 2>&1 &
set -u
O=/data3/venkatavks/arl_outputs/ttrl
E8=/data3/venkatavks/arl_outputs/8x/outputs/eval
S2=/data3/venkatavks/arl_outputs/strategy
B="ssh -F $HOME/.brev/ssh_config -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20 arl-ttrl"
mkdir -p $O
cd /data3/venkatavks/arl_tmp/ttrl/ARL_Project && . ../../env.sh && export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=
for ds in minif2f proofnet; do
  until [ -s $O/ttrl_$ds.jsonl.gz ]; do
    $B "test -s /data/samples/ttrl_$ds.jsonl.gz" 2>/dev/null && \
      scp -q -F $HOME/.brev/ssh_config -o ControlPath=none arl-ttrl:/data/samples/ttrl_$ds.jsonl.gz $O/ttrl_$ds.tmp.gz && \
      mv $O/ttrl_$ds.tmp.gz $O/ttrl_$ds.jsonl.gz
    [ -s $O/ttrl_$ds.jsonl.gz ] || sleep 30
  done
  echo "$(date '+%F %T') pulled $ds"
done
$B "cat /data/samples/ADAPTER" > $O/ADAPTER 2>/dev/null
ss -ltn | grep -q :50058 || ssh -f -N -F $HOME/.brev/ssh_config -o ControlPath=none -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:50058:127.0.0.1:50051 arl-cpu2
printf "127.0.0.1:50061 4\n127.0.0.1:50058 6\n" > $O/backends.txt
export ARL_LEAN_BACKENDS_FILE=$O/backends.txt
for ds in minif2f proofnet; do
  n=244; [ $ds = proofnet ] && n=186
  python -m common.eval_verify --timeout 60 --chunk 1000 --samples $O/ttrl_$ds.jsonl.gz --out $O/verify_ttrl_$ds.jsonl \
    --problems $n > $O/verify_$ds.log 2>&1
  echo "$(date '+%F %T') verified $ds"
done
python -m plan.diagnostics.ttrl.final_eval --problems 244 --new $O/ttrl_minif2f.jsonl.gz --new_verify $O/verify_ttrl_minif2f.jsonl \
  --ref base=$E8/base_minif2f.jsonl.gz:$E8/verify_base.jsonl \
  --ref s200=$S2/step_00200_minif2f.jsonl.gz:$S2/verify_step_00200_a.jsonl,$S2/verify_step_00200_b.jsonl > $O/score_minif2f.json
python -m plan.diagnostics.ttrl.final_eval --problems 186 --new $O/ttrl_proofnet.jsonl.gz --new_verify $O/verify_ttrl_proofnet.jsonl \
  --ref base=$E8/base_proofnet.jsonl.gz:$E8/verify_base.jsonl > $O/score_proofnet.json
touch $O/FINAL_DONE
