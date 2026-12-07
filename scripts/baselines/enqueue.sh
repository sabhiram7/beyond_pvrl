#!/bin/bash
# Laptop: drops the baseline queue jobs into the 8x window's queue and starts a queue worker on every
# idle GPU: no process, no live gpu_chain (it drains the queue itself), no worker. Queue workers exit
# when the queue is empty, so jobs dropped late need new ones.
#   scripts/baselines/enqueue.sh [box] [job ...]     (default: arl-8x, every job in scripts/baselines/queue)
set -eu
BOX=${1:-arl-8x}; shift || true
cd "$(dirname "$0")/queue"
JOBS=("$@"); [ ${#JOBS[@]} -gt 0 ] || JOBS=(*.sh)
ssh "$BOX" 'mkdir -p /data/queue_in /data/queue'
scp "${JOBS[@]}" "$BOX":/data/queue_in/
ssh "$BOX" 'bash -s' <<'REMOTE'
set -u
cd /data/queue_in && for f in *.sh; do [ -e "/data/queue/done/$f" ] || mv "$f" /data/queue/; done
cd /data/ARL_Project && source /data/env.sh
export ARL_LEAN_SERVER=127.0.0.1:50051 EVAL_DIR=/data/outputs/eval CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
nvidia-smi --query-gpu=index,uuid --format=csv,noheader | while IFS=', ' read -r i u; do
  ls /data/queue/*.sh >/dev/null 2>&1 || break
  # a live gpu_chain drains the queue itself when its arm is done; only idle GPUs get a new worker
  if ! grep -q "$u" <<< "$busy" && ! pgrep -f "gpu_chain.sh $i " >/dev/null && ! pgrep -f "queue_worker.sh $i\$" >/dev/null; then
    setsid nohup bash common/launch/queue_worker.sh "$i" > /dev/null 2>&1 < /dev/null &
    echo "queue worker on gpu $i"; sleep 2
  fi
done
ls /data/queue
REMOTE
