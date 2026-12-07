#!/bin/bash
# Runs on vivi next to verify_driver.sh (which goes through the shards from the front on a remote pool):
# verifies shards from the back with local REPLs, sized to the free slots under the 24-REPL cap, into its
# own output file. Stops before any shard the front driver has started (it logs "shardN.jsonl.gz workers"),
# and skips shards another driver has claimed (mkdir <shard>.claim).
# Never time-limit or kill eval_verify: that orphans its REPLs.
#   verify_local.sh <samples dir> <out jsonl> <front driver log> [max workers]
S=$1; OUT=$2; FRONT=$3; MAXW=${4:-10}; CAP=24
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=/data3/venkatavks/arl_tmp/opener_test/ARL_Project
cd $PYTHONPATH
unset ARL_LEAN_SERVER
for f in $(ls $S/shard*.jsonl.gz | sort -Vr); do
  b=$(basename $f)
  [ -e $f.verified ] && continue
  grep -q "$b workers" $FRONT && { echo "$(date +%T) front driver has $b, stopping"; break; }
  mkdir $f.claim 2>/dev/null || { echo "$(date +%T) $b claimed by another driver"; continue; }
  until [ -e $f.verified ]; do
    used=$(pgrep -xc repl); free=$((CAP - used)); w=$(( free < MAXW ? free : MAXW ))
    if [ $w -lt 2 ]; then echo "$(date +%T) waiting: repl $used/$CAP"; sleep 120; continue; fi
    echo "$(date +%T) $b local workers $w (repl $used/$CAP before)"
    ARL_LEAN_WORKERS=$w python -m common.eval_verify --timeout 60 --chunk 200 --verify_only \
      --samples $f --out $OUT --problems 244 && touch $f.verified
    sleep 20
  done
done
echo "$(date +%T) LOCAL_DONE"
