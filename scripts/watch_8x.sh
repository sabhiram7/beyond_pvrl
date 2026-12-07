#!/bin/bash
# Runs on vivi for the whole 8x window. Every INTERVAL s it probes the box and logs each arm's step.
# It alerts (log line "ALERT", box file /data/logs/IDLE_GPUS) on any GPU idle for over IDLE_MIN minutes
# and on a box with nothing useful running; alerts never delete (fixing vs deleting is a judgment call).
# Every PULL_EVERY s it pulls artifacts to DEST: runs without optimizer checkpoints, eval outputs, logs.
# It does a final checksummed pull and then `brev delete`s the box when one of these happens:
#   - the window is done (WINDOW_DONE, written only when every arm succeeded); a failed arm (WINDOW_FAILED)
#     gets a pull and an alert, and the box is kept
#   - safety net: nothing useful has run for IDLE_DELETE_MIN (180) min, i.e. nobody acted on the alerts
#     (useful = a GPU process or a trainer/eval/verify process; ~/HOLD on the box also counts; 0 = off)
#   - the spend reaches CAP_USD - PULL_RESERVE_USD (running jobs are killed first, then pulled)
# At CAP_USD it tries one more final pull, then deletes even if that pull fails; so does MAX_UNREACHABLE failed probes.
# Pulls take each checkpoint's LoRA weights but not its optimizer state.
#   setsid nohup ~/bin/watch_8x.sh arl-8x > ~/logs/watch_arl-8x.log 2>&1 < /dev/null &
# Env:
#   CREATED: epoch seconds when the box was created (default: now)
#   RATE: 12.96
#   CAP_USD: 260
#   DEST: /data3/venkatavks/arl_outputs/8x
#   DRY_RUN=1: log the delete instead of doing it
#   END_ACTION=stop: brev stop instead of delete (stoppable boxes such as arl-a100)
#   BREV, SSH_CMD, ROOT: test hooks
set -u
BOX=${1:?box}
RATE=${RATE:-12.96}
CAP_USD=${CAP_USD:-260}
PULL_RESERVE_USD=${PULL_RESERVE_USD:-10}
CREATED=${CREATED:-$(date +%s)}
DEST=${DEST:-/data3/venkatavks/arl_outputs/8x}
INTERVAL=${INTERVAL:-300}
PULL_EVERY=${PULL_EVERY:-1800}
IDLE_MIN=${IDLE_MIN:-15}
IDLE_DELETE_MIN=${IDLE_DELETE_MIN:-180}
USEFUL_RE=${USEFUL_RE:-'common\.(trainer|eval_generate|eval_verify)|common/launch/(gpu_chain|queue_worker)'}
MAX_UNREACHABLE=${MAX_UNREACHABLE:-24}
DRY_RUN=${DRY_RUN:-0}
END_ACTION=${END_ACTION:-delete}
BREV=${BREV:-$HOME/bin/brev}
ROOT=${ROOT:-/data}
read -r -a SSH <<< "${SSH_CMD:-ssh -F $HOME/.brev/ssh_config -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o LogLevel=ERROR $BOX}"
RSH="${SSH[*]:0:${#SSH[@]}-1}"
HOST=${SSH[-1]}

log() { echo "$(date '+%F %T') $*"; }
spent() { awk -v s="$(( $(date +%s) - CREATED ))" -v r="$RATE" 'BEGIN { printf "%.0f", s / 3600 * r }'; }
box() { timeout "${2:-120}" "${SSH[@]}" "$1"; }
status() { timeout 60 "$BREV" ls 2>/dev/null | awk -v n="$BOX" '$1==n {print $2}'; }

exec 9> "/tmp/watch8x_${BOX}_$(id -u).lock"
flock -n 9 || { log "another watcher for $BOX runs"; exit 3; }
mkdir -p "$DEST"

probe() {
  box "R=$ROOT RE='$USEFUL_RE' bash -s" <<'EOF'
[ -e $R/logs/WINDOW_DONE ] && echo window_done
[ -e $R/logs/WINDOW_ABORTED ] && echo window_aborted
[ -e $R/logs/WINDOW_FAILED ] && echo window_failed
[ -e $R/logs/window.pid ] && echo window_started
[ -e ~/HOLD ] && echo hold
pgrep -f "$RE" > /dev/null && echo useful
if command -v nvidia-smi > /dev/null; then
  declare -A idx
  while IFS=', ' read -r i u; do idx[$u]=$i; done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  busy=" "
  while IFS=', ' read -r u p; do [ -n "$u" ] && busy+="${idx[$u]} "; done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
  echo "gpus ${#idx[@]}"
  echo "busy$busy"
fi
for d in $R/runs/*/; do [ -d "$d" ] && echo "arm $(basename "$d") $(wc -l < "$d/metrics.jsonl" 2>/dev/null || echo 0)$([ -e "$d/CHAIN_FAILED" ] && echo ' FAILED')$([ -e "$d/CHAIN_END" ] && echo ' END')"; done
echo ok
EOF
}

pull() {  # parallel rsync streams, one per arm plus outputs and logs; checkpoint LoRA weights come too, optimizer state stays behind
  local arms
  arms=$(box "ls $ROOT/runs 2>/dev/null") || return 1
  mkdir -p "$DEST/runs"
  local pids=()
  for a in $arms; do
    rsync -a --partial --exclude 'ckpt/*/trainer_state.pt' --exclude 'ckpt/.tmp*' --exclude '*.tmp*' -e "$RSH" "$HOST:$ROOT/runs/$a" "$DEST/runs/" & pids+=($!)
  done
  for d in outputs logs; do rsync -a --partial --exclude '*.tmp*' -e "$RSH" "$HOST:$ROOT/$d" "$DEST/" & pids+=($!); done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

final_pull() {  # manifest on the box, pull, verify here; 3 tries
  box "cd $ROOT && find runs outputs logs -type f ! -name trainer_state.pt ! -path '*/ckpt/.tmp*' ! -name '*.tmp*' -print0 | xargs -0 -r -P 16 -n 200 sha256sum > MANIFEST.sha256" 900 || return 1
  for try in 1 2 3; do
    pull && rsync -a -e "$RSH" "$HOST:$ROOT/MANIFEST.sha256" "$DEST/" \
      && (cd "$DEST" && sha256sum -c --quiet MANIFEST.sha256) && { log "final pull verified: $(wc -l < "$DEST/MANIFEST.sha256") files, $(du -sh "$DEST" | cut -f1)"; return 0; }
    log "final pull try $try failed"
  done
  return 1
}

delete_box() {
  if [ "$END_ACTION" = stop ]; then
    log "STOP $BOX ($1), spent ~\$$(spent)"
    [ "$DRY_RUN" = 1 ] && { log "DRY_RUN: would brev stop $BOX"; exit 0; }
    for try in 1 2 3 4 5; do
      timeout 300 "$BREV" stop "$BOX" < /dev/null > /dev/null 2>&1; sleep 60
      s=$(status); case $s in STOPPED|STOPPING) log "$BOX is $s"; exit 0 ;; esac
      log "stop try $try: status $s"
    done
    log "FAILED TO STOP $BOX, stop it by hand"; exit 1
  fi
  log "DELETE $BOX ($1), spent ~\$$(spent)"
  [ "$DRY_RUN" = 1 ] && { log "DRY_RUN: would brev delete $BOX"; exit 0; }
  for try in 1 2 3 4 5; do
    timeout 300 "$BREV" delete "$BOX" < /dev/null > /dev/null 2>&1
    sleep 30
    s=$(status)
    case $s in ""|DELETING|DELETED|TERMINATING) log "$BOX is ${s:-gone}"; exit 0 ;; esac
    log "delete try $try: status $s"
  done
  log "FAILED TO DELETE $BOX, delete it by hand"
  exit 1
}

finish() {  # $1 reason, $2 = kill to stop running jobs first
  [ "${2:-}" = kill ] && box "pkill -f '[c]ommon/launch|[c]ommon\\.'; sleep 10; pkill -9 -f '[c]ommon/launch|[c]ommon\\.'" 60
  if final_pull; then delete_box "$1"; fi
  log "final pull NOT verified; keeping $BOX until the hard cap (\$$CAP_USD) or a fixed pull"
}

log "watching $BOX: cap \$$CAP_USD at \$$RATE/h, created $(date -d @"$CREATED" '+%F %T'), dest $DEST, dry run $DRY_RUN"
declare -A last_busy
fails=0; last_pull=$(date +%s); last_useful=$(date +%s); pulled_ok=0
while true; do
  s=$(status)
  if [ "$s" != RUNNING ] && [ -n "$s" ]; then log "$BOX is $s"; fi
  [ -z "$s" ] && [ "$DRY_RUN" != 1 ] && { log "$BOX not in brev ls (deleted or auth); retrying"; }

  now=$(date +%s); usd=$(spent)
  if [ "$usd" -ge "$CAP_USD" ]; then final_pull || log "hard cap: last pull not verified"; delete_box "hard cap \$$CAP_USD"; fi

  out=$(probe)
  if ! grep -q '^ok$' <<<"$out"; then
    fails=$((fails + 1)); log "probe failed ($fails in a row)"; timeout 120 "$BREV" refresh > /dev/null 2>&1
    [ "$fails" -ge "$MAX_UNREACHABLE" ] && delete_box "unreachable for $fails probes (last good pull kept in $DEST)"
    sleep "$INTERVAL"; continue
  fi
  fails=0
  log "\$$usd | $(grep '^arm' <<<"$out" | cut -d' ' -f2- | tr '\n' ';') busy:$(grep '^busy' <<<"$out" | cut -c5-)"

  if [ $((usd + PULL_RESERVE_USD)) -ge "$CAP_USD" ] && [ $pulled_ok = 0 ]; then
    log "soft cap reached"; finish "soft cap" kill; pulled_ok=1
  fi
  if grep -qE '^(window_failed|window_aborted)$' <<<"$out" || grep -q '^arm .* FAILED' <<<"$out"; then
    [ "${failed_pulled:-0}" = 0 ] && { pull && log "ALERT: an arm FAILED; logs and checkpoints pulled, box kept for a fix" || log "ALERT: an arm FAILED; pull failed"; failed_pulled=1; }
  fi
  if grep -q '^window_done$' <<<"$out" && [ $pulled_ok = 0 ]; then
    if grep -q '^arm .* FAILED' <<<"$out"; then log "ALERT: window done with a FAILED arm; not deleting (idle safety net still applies)"
    else finish "window done"; pulled_ok=1; fi
  fi

  hold=$(grep -c '^hold$' <<<"$out")
  if grep -q '^useful$' <<<"$out" || [ "$(grep '^busy' <<<"$out" | wc -w)" -gt 1 ] || [ "$hold" = 1 ]; then last_useful=$now; fi
  if grep -q '^window_started$' <<<"$out"; then
    n=$(awk '/^gpus/ {print $2}' <<<"$out"); idle=()
    for ((g = 0; g < ${n:-0}; g++)); do
      if grep -q "^busy.* $g " <<<"$out "; then last_busy[$g]=$now; fi
      [ $(( now - ${last_busy[$g]:-$now} )) -ge $(( IDLE_MIN * 60 )) ] && idle+=("$g")
      : "${last_busy[$g]:=$now}"
    done
    if [ ${#idle[@]} -gt 0 ]; then
      log "ALERT: GPUs idle >${IDLE_MIN}min: ${idle[*]}"
      box "echo '$(date '+%F %T') ${idle[*]}' > $ROOT/logs/IDLE_GPUS" 30
    else
      box "rm -f $ROOT/logs/IDLE_GPUS" 30
    fi
    idle_s=$(( now - last_useful ))
    [ $idle_s -ge $(( IDLE_MIN * 60 )) ] && log "ALERT: nothing useful running for $((idle_s / 60)) min$(grep -q window_aborted <<<"$out" && echo ' (window aborted)')"
    if [ "$IDLE_DELETE_MIN" -gt 0 ] && [ $idle_s -ge $(( IDLE_DELETE_MIN * 60 )) ] && [ $pulled_ok = 0 ]; then
      finish "idle ${IDLE_DELETE_MIN}+ min with no action"; pulled_ok=1
    fi
  fi
  if [ $pulled_ok = 1 ] && [ "${retry:-0}" = 1 ]; then
    final_pull && delete_box "verified pull after retry"
  elif [ $(( now - last_pull )) -ge "$PULL_EVERY" ]; then
    pull && log "periodic pull ok ($(du -sh "$DEST" | cut -f1))" || log "periodic pull failed"; last_pull=$now
  fi
  retry=$pulled_ok
  sleep "$INTERVAL"
done
