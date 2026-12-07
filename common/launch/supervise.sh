#!/bin/bash
# Runs one training arm and resumes it from its latest checkpoint if it crashes (at most 3 restarts).
# Stops for good when the run writes DONE, STOPPED (max_steps reached) or ABORT. The trainer runs in
# its own process group so a crash cleanup kills exactly its vLLM EngineCore and Lean workers.
#   supervise.sh <config.json> <run_dir> [extra trainer args...]
CFG=$1; RUN=$2; shift 2
mkdir -p "$RUN"
for try in 0 1 2 3; do
  setsid python -m common.trainer --config "$CFG" --run_dir "$RUN" "$@" >> "$RUN/train.log" 2>&1 &
  PID=$!
  echo $PID > "$RUN/trainer.pid"
  wait $PID
  kill -9 -- -$PID 2>/dev/null
  sleep 5
  [ -e "$RUN/DONE" ] && exit 0
  [ -e "$RUN/STOPPED" ] && exit 0
  [ -e "$RUN/ABORT" ] && exit 2
  echo "$(date '+%F %T') trainer exited without DONE (try $try), resuming" >> "$RUN/supervise.log"
  sleep 25
done
exit 1
