#!/bin/bash
# Runs on vivi: verifies the opener-test shards in order, one eval_verify per shard, each sized to the Lean
# slots free under the shared 24-REPL cap at its start (pgrep -xc repl). Waits while fewer than 2 are free.
# Never time-limit or kill eval_verify: that orphans its REPLs, which spin forever and eat the cap.
# Resumable: eval_verify skips codes already in the output; a shard is marked done only on success.
# With ARL_LEAN_SERVER=host:port set, verifies on that shared pool instead and starts no local REPLs.
#   [ARL_LEAN_SERVER=127.0.0.1:50051] verify_driver.sh <samples dir> <out jsonl> [max workers]
S=$1; OUT=$2; MAXW=${3:-12}; CAP=24
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=/data3/venkatavks/arl_tmp/opener_test/ARL_Project
cd $PYTHONPATH
for f in $(ls $S/shard*.jsonl.gz | sort -V); do
  [ -e $f.verified ] && continue
  until [ -e $f.verified ]; do
    used=$(pgrep -xc repl); free=$((CAP - used)); w=$(( free < MAXW ? free : MAXW ))
    [ -n "$ARL_LEAN_SERVER" ] && w=$MAXW
    if [ $w -lt 2 ]; then echo "$(date +%T) waiting: repl $used/$CAP"; sleep 120; continue; fi
    echo "$(date +%T) $(basename $f) workers $w (repl $used/$CAP before) server ${ARL_LEAN_SERVER:-none}"
    ARL_LEAN_WORKERS=$w python -m common.eval_verify --timeout 60 --chunk 200 --verify_only \
      --samples $f --out $OUT --problems 244 && touch $f.verified
    sleep 20
  done
done
echo "$(date +%T) ALL_VERIFIED"; touch $S/ALL_VERIFIED
