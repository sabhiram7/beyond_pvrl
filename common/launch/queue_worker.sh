#!/bin/bash
# Runs queued GPU jobs (/data/queue/NN_name.sh, in name order) on one GPU until none are left. A job is
# claimed by an atomic mv, so several GPUs can drain the queue at once. Job scripts get $GPU.
#   queue_worker.sh <gpu>
set -u
GPU=$1
Q=${QUEUE_DIR:-/data/queue}
WLOG=${WINDOW_LOG:-/data/logs/window.log}
mkdir -p $Q/taken $Q/done
while true; do
  job=""
  for f in $Q/*.sh; do
    [ -e "$f" ] || break
    b=$(basename "$f")
    mv "$f" "$Q/taken/$b" 2>/dev/null && { job=$b; break; }
  done
  [ -z "$job" ] && exit 0
  echo "$(date '+%F %T') [gpu$GPU queue] start $job" >> "$WLOG"
  GPU=$GPU bash "$Q/taken/$job" >> "$(dirname "$WLOG")/queue_${job%.sh}.log" 2>&1
  echo "$(date '+%F %T') [gpu$GPU queue] end $job rc=$?" >> "$WLOG"
  mv "$Q/taken/$job" "$Q/done/$job"
done
