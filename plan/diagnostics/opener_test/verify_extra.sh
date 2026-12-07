#!/bin/bash
# Runs on vivi: one extra eval_verify client on the remote pool for one shard nobody has started, with its
# own output file and large chunks, so several clients keep the pool busy while each waits on its slowest
# 60 s timeout. Marks the shard verified on success so the other drivers skip it.
# Claims the shard with mkdir <shard>.claim first and exits if another driver holds it.
# Never time-limit or kill eval_verify mid-run.
#   ARL_LEAN_SERVER=127.0.0.1:50053 verify_extra.sh <shard file> <out jsonl> [chunk]
F=$1; OUT=$2; CHUNK=${3:-1000}
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=/data3/venkatavks/arl_tmp/opener_test/ARL_Project
cd $PYTHONPATH
[ -n "$ARL_LEAN_SERVER" ] || { echo "ARL_LEAN_SERVER not set"; exit 1; }
[ -e $F.verified ] || mkdir $F.claim 2>/dev/null || { echo "$(date +%T) $(basename $F) claimed by another driver"; exit 0; }
until [ -e $F.verified ]; do
  echo "$(date +%T) $(basename $F) remote chunk $CHUNK"
  python -m common.eval_verify --timeout 60 --chunk $CHUNK --verify_only --samples $F --out $OUT --problems 244 \
    && touch $F.verified
  sleep 20
done
echo "$(date +%T) EXTRA_DONE $(basename $F)"
