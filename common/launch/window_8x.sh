#!/bin/bash
# The 8x A100 window, after common/launch/box_setup_8x.sh: self-test, one shared Lean pool sized by
# CPUs and RAM, one gpu_chain.sh per GPU (train -> eval -> queue), then results. Ends with
# /data/logs/WINDOW_DONE, which tells the vivi watcher (scripts/watch_8x.sh) to pull and delete the box.
#   cd /data/ARL_Project && setsid nohup bash common/launch/window_8x.sh [arms file] > /dev/null 2>&1 &
# Env: OURS_CFG, RANDFORK_CFG (default the method agent's configs), OURS_SET, RANDFORK_SET, TOKMATCH_SET; FORK_INFER_CMD, CLOSER_CMD
# (inference-time baselines, run on free GPUs once arms finish); EVAL_N (64); SKIP_SELFTEST=1.
set -u
ARMS=${1:-common/launch/arms_8x.txt}
source /data/env.sh
cd /data/ARL_Project || exit 1
LOG=/data/logs/window.log
E=/data/outputs/eval
Q=/data/queue
mkdir -p /data/runs $E $Q /data/logs
log() { echo "$(date '+%F %T') $*" >> $LOG; }
die() { log "WINDOW ABORTED: $*"; echo "$*" > /data/logs/WINDOW_ABORTED; exit 1; }
echo $$ > /data/logs/window.pid
[ -e /data/logs/SETUP_OK ] || die "setup not finished"
export LORA_ALL=${LORA_ALL:-'["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'}
export OURS_CFG=${OURS_CFG:-common/configs/ours.json} RANDFORK_CFG=${RANDFORK_CFG:-common/configs/ours_randfork.json}
export OURS_SET=${OURS_SET:-} RANDFORK_SET=${RANDFORK_SET:-} TOKMATCH_SET=${TOKMATCH_SET:-group_size=5}

# 1. expand and validate every arm before spending anything
LINES=()
while IFS= read -r raw; do
  [[ $raw =~ ^[[:space:]]*(#|$) ]] && continue
  line=$(python -c 'import os, sys; print(os.path.expandvars(sys.argv[1]))' "$raw")
  [[ $line == *'${'* ]] && die "unset variable in arm line: $raw"
  read -r -a parts <<< "$line"
  [ ${#parts[@]} -ge 2 ] && [ -f "${parts[1]}" ] || die "bad arm (missing config?): $line"
  LINES+=("$line")
done < "$ARMS"
[ ${#LINES[@]} -le "$(nvidia-smi -L | wc -l)" ] || die "more arms than GPUs"
log "arms: ${#LINES[@]}"

# 2. self-test (Lean golden tests included)
if [ "${SKIP_SELFTEST:-0}" != 1 ]; then
  T=(common/tests pvrl/tests); [ -d plan/tests ] && T+=(plan/tests)
  env -u ARL_LEAN_SERVER -u ARL_LEAN_LOCAL_WORKERS ARL_LEAN=1 ARL_LEAN_WORKERS=${SELFTEST_WORKERS:-32} python -m pytest -q -x -p no:cacheprovider "${T[@]}" >> $LOG 2>&1 || die "self-test failed"
  log "self-test ok"
fi

# 3. one Lean pool for all arms, on the CPUs the trainers don't use; capped by RAM (~6 GB per REPL)
# ARL_LEAN_SERVER set beforehand means the pool lives elsewhere (common/launch/lean_vm.sh, reached by ssh tunnel)
if [ -z "${ARL_LEAN_SERVER:-}" ]; then
NCPU=$(nproc)
MEM=$(free -g | awk '/Mem/ {print $2}')
TRAIN_CPUS=$(( ${#LINES[@]} * 5 ))
W_CPU=$(( NCPU - TRAIN_CPUS ))
W_RAM=$(( (MEM - ${#LINES[@]} * ${ARM_RAM_GB:-40} - 40) / ${LEAN_GB:-6} ))
LEAN_WORKERS=${LEAN_WORKERS:-$(( W_CPU < W_RAM ? W_CPU : W_RAM ))}
[ "$LEAN_WORKERS" -ge "${LEAN_MIN:-64}" ] || die "only $LEAN_WORKERS Lean workers fit ($NCPU cpus, $MEM GB RAM)"
log "lean pool: $LEAN_WORKERS workers on cpus $TRAIN_CPUS-$((NCPU - 1)) (cpu bound $W_CPU, ram bound $W_RAM)"
setsid nohup bash -c "while true; do taskset -c $TRAIN_CPUS-$((NCPU - 1)) python -m common.verifier_server --port 50051 \
  --workers $LEAN_WORKERS; echo \"\$(date) verifier server exited, restarting\"; sleep 5; done" \
  > /data/logs/verifier_server.log 2>&1 < /dev/null &
echo $! > /data/logs/verifier_server.pid
until python -c "import socket; socket.create_connection(('127.0.0.1', 50051), 2)" 2>/dev/null; do sleep 5; done
export ARL_LEAN_SERVER=127.0.0.1:50051
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EVAL_DIR=$E

# 4. queue: base eval first, then the inference-time baselines (they reuse the base samples)
[ "${SKIP_BASE_EVAL:-0}" = 1 ] || echo 'bash common/launch/eval_model.sh base "$GPU"' > $Q/00_base_eval.sh
[ -n "${FORK_INFER_CMD:-}" ] && printf 'until [ -e %s/base.EVAL_DONE ] || [ -e %s/done/00_base_eval.sh ]; do sleep 30; done\n%s\n' "$E" "$Q" "$FORK_INFER_CMD" > $Q/10_fork_infer.sh
[ -n "${CLOSER_CMD:-}" ] && printf 'until [ -e %s/base.EVAL_DONE ] || [ -e %s/done/00_base_eval.sh ]; do sleep 30; done\n%s\n' "$E" "$Q" "$CLOSER_CMD" > $Q/20_closer.sh

# 5. one chain per GPU
NAMES=()
gpu=0
for line in "${LINES[@]}"; do
  read -r -a parts <<< "$line"
  NAMES+=("${parts[0]}")
  setsid nohup bash common/launch/gpu_chain.sh $gpu "${parts[@]}" > /dev/null 2>&1 < /dev/null &
  log "gpu $gpu: ${parts[*]} (chain pid $!)"
  gpu=$((gpu + 1))
done
# a GPU without an arm drains the queue from the start
for ((g = gpu; g < $(nvidia-smi -L | wc -l); g++)); do
  setsid nohup bash common/launch/queue_worker.sh $g > /dev/null 2>&1 < /dev/null &
done

# 6. done when every arm is settled, the queue is empty and no chain runs (covers hand relaunches)
settled() {
  for n in "${NAMES[@]}"; do [ -e /data/runs/$n/CHAIN_END ] || [ -e /data/runs/$n/CHAIN_FAILED ] || return 1; done
  compgen -G "$Q/*.sh" > /dev/null && return 1
  compgen -G "$Q/taken/*.sh" > /dev/null && return 1
  pgrep -f 'common/launch/(gpu_chain|queue_worker|eval_model).sh' > /dev/null && return 1
  return 0
}
until settled; do sleep 60; done
log "all chains settled; collecting results"
python common/launch/collect_results.py $E /data/outputs/results_8x >> $LOG 2>&1 || log "collect_results failed"
FAILED=0
for n in "${NAMES[@]}"; do [ -e /data/runs/$n/CHAIN_FAILED ] && { log "arm $n FAILED"; FAILED=1; }; done
# WINDOW_DONE lets the watcher pull and then delete or stop the box, so it is written only when every arm succeeded
if [ $FAILED = 1 ]; then log "WINDOW FAILED"; touch /data/logs/WINDOW_FAILED; else log "WINDOW DONE"; touch /data/logs/WINDOW_DONE; fi
