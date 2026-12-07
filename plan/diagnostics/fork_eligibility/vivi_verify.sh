#!/bin/bash
# On vivi: pulls the fork and control samples from arl-a100 once generated, verifies them (24 Lean
# workers, 15 s like training) and writes the go/no-go numbers to gate/fork/rescue.json.
source /data3/venkatavks/arl_tmp/env.sh
cd /data3/venkatavks/arl_tmp/ARL_Project
F=/data3/venkatavks/arl_tmp/gate/fork
B="ssh -F $HOME/.brev/ssh_config"
until $B arl-a100 test -e /data/outputs/fork/GEN_DONE 2>/dev/null; do sleep 30; done
rsync -a -e "$B" arl-a100:/data/outputs/fork/fork.jsonl.gz arl-a100:/data/outputs/fork/control.jsonl.gz $F/
export ARL_LEAN_WORKERS=24 OMP_NUM_THREADS=1
python -m common.eval_verify --timeout 15 --samples $F/fork.jsonl.gz $F/control.jsonl.gz --out $F/results.jsonl \
  --problems 1 --verify_only
python -m plan.diagnostics.fork_eligibility.rescue --prompts $F/prompts.jsonl --forks $F/fork.jsonl.gz \
  --control $F/control.jsonl.gz --results $F/results.jsonl --out $F/rescue.json
echo DONE > $F/DONE
