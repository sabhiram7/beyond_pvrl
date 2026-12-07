#!/bin/bash
# Everything one GPU does in the 8x window: train its arm (supervised, resumes after crashes), evaluate
# the final adapter, then take jobs from the queue (/data/queue/*.sh, e.g. the base eval and the
# inference-time baselines) until the queue is empty. Writes <run>/CHAIN_END when the arm is settled.
# Relaunching a fixed arm by hand is the same command; the trainer resumes from its last checkpoint.
#   gpu_chain.sh <gpu> <name> <config.json> [key=json overrides...]
set -u
GPU=$1; NAME=$2; CFG=$3; shift 3
RUN=/data/runs/$NAME
LOG=/data/logs/window.log
log() { echo "$(date '+%F %T') [gpu$GPU $NAME] $*" >> $LOG; }
mkdir -p "$RUN"
rm -f "$RUN/CHAIN_END" "$RUN/CHAIN_FAILED"
SET=()
[ $# -gt 0 ] && SET=(--set "$@")
log "train start ${SET[*]}"
PIN=(taskset -c $((GPU * 5))-$((GPU * 5 + 4)))
[ -n "${ARL_LEAN_LOCAL_WORKERS:-}" ] && PIN=()
CUDA_VISIBLE_DEVICES=$GPU ARL_RUN_NAME=$NAME "${PIN[@]}" \
  bash common/launch/supervise.sh "$CFG" "$RUN" "${SET[@]}"
rc=$?
AD=$(ls -d "$RUN"/adapters/step_* 2>/dev/null | tail -1)
if [ $rc = 0 ] && [ -n "$AD" ] && { [ -e "$RUN/DONE" ] || [ -e "$RUN/STOPPED" ]; }; then
  log "train done ($AD), eval"
  bash common/launch/eval_model.sh "$NAME" "$GPU" "$AD" >> "/data/logs/eval_$NAME.log" 2>&1 || log "EVAL FAILED"
  touch "$RUN/CHAIN_END"
else
  log "TRAIN FAILED rc=$rc (ABORT=$([ -e "$RUN/ABORT" ] && echo yes || echo no)); GPU goes to the queue"
  touch "$RUN/CHAIN_FAILED"
fi
bash common/launch/queue_worker.sh "$GPU"
