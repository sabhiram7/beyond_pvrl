#!/bin/bash
# Runs on vivi: pulls the CoT samples from arl-eval and verifies each model strict 60 s with two clients (problem
# halves) through the arl-cpu2 pool forward on 127.0.0.1:50057.   verify.sh <model> [<model> ...]
set -eu
. /data3/venkatavks/arl_tmp/env.sh
cd /data3/venkatavks/arl_tmp/ARL_strat
O=/data3/venkatavks/arl_outputs/cot_eval
mkdir -p $O
ss -ltn | grep -q :50057 || ssh -f -N -o ControlPath=none -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L 127.0.0.1:50057:127.0.0.1:50051 arl-cpu2
export ARL_LEAN_SERVER=127.0.0.1:50057
for m in "$@"; do
  S=$O/${m}_minif2f.jsonl.gz
  [ -s $S ] || { scp -o ControlPath=none arl-eval:/data/samples/cot/${m}_minif2f.jsonl.gz $S.tmp && mv $S.tmp $S; }
  python -m plan.diagnostics.cot_eval.halves $S $O/${m}_a.jsonl.gz $O/${m}_b.jsonl.gz
  for p in a b; do
    python -m common.eval_verify --timeout 60 --chunk 1000 --samples $O/${m}_$p.jsonl.gz \
      --out $O/verify_${m}_$p.jsonl --problems 244 --verify_only > $O/verify_${m}_$p.log 2>&1 &
  done
  wait
  touch $O/$m.VERIFIED
done
