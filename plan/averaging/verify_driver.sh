#!/bin/bash
# Runs on vivi: verifies each variant's eval samples (60 s, strict criterion of the 8x eval) with at most
# 8 Lean workers, after copying the 8x verdicts of identical codes. Takes only what keeps vivi's shared
# REPL count under 24 and waits while that is fewer than 2. Never time-limit eval_verify: killing it
# orphans its REPLs.
#   verify_driver.sh <eval_dir> <dataset> <variant> [<variant> ...]
set -u
E=$1; DS=$2; shift 2
N=244; [ "$DS" = proofnet ] && N=186
MAXW=${WORKERS:-8}
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=/data3/venkatavks/arl_tmp/averaging/repo
cd "$PYTHONPATH"
for v in "$@"; do
  s=$E/${v}_$DS.jsonl.gz
  [ -e "$E/$v.VERIFIED_$DS" ] && continue
  while [ ! -s "$s" ]; do sleep 60; done
  python -m plan.averaging.seed_cache --samples "$s" --out "$E/verify_$v.jsonl" --from /data3/venkatavks/arl_outputs/8x/outputs/eval
  while :; do
    W=$(( 23 - $(pgrep -xc repl) )); [ $W -gt $MAXW ] && W=$MAXW
    [ $W -ge 2 ] && break
    echo "$(date +%T) lean cap full, waiting"; sleep 120
  done
  echo "$(date +%T) $v $DS workers $W"
  ARL_LEAN_WORKERS=$W python -m common.eval_verify --timeout 60 --chunk 500 --samples "$s" \
    --out "$E/verify_$v.jsonl" --problems $N > "$E/summary_${v}_$DS.txt" && touch "$E/$v.VERIFIED_$DS"
done
echo "$(date +%T) done"
