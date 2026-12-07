#!/bin/bash
# Lean pool on a CPU-only VM, reached from the GPU boxes by ssh tunnel only. The pool's transport is pickle with a
# fixed key, so it stays on 127.0.0.1 and no port is opened. Single training header only; verify eval sets elsewhere.
#   on the VM:      LEAN_WORKERS=60 setsid nohup bash common/launch/lean_vm.sh > /data/logs/verifier_vm.log 2>&1 < /dev/null &
#   on a GPU box:   ssh -f -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L 50051:127.0.0.1:50051 <vm>
#                   export ARL_LEAN_SERVER=127.0.0.1:50051
set -u
source "${ARL_ENV:-/data/env.sh}"
cd "${ARL_ROOT:-/data/ARL_Project}" || exit 1
export ARL_MAX_ENVS=1 ARL_RECYCLE_AFTER=${ARL_RECYCLE_AFTER:-100} ARL_MAX_USS_GB=${ARL_MAX_USS_GB:-2.5} ARL_MAX_RSS_GB=${ARL_MAX_RSS_GB:-8}
export OMP_NUM_THREADS=1
while true; do
  python -m common.verifier_server --port "${LEAN_PORT:-50051}" --workers "${LEAN_WORKERS:-60}"
  echo "$(date) verifier server exited, restarting"
  sleep 5
done
