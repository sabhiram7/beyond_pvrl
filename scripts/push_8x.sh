#!/bin/bash
# Runs on vivi. Streams the staged Lean shards (scripts/stage_lean_8x.sh) and the datasets into a box's
# /data over parallel ssh streams, then writes /data/LEAN_PUSHED for common/launch/box_setup_8x.sh.
# 1.6 GB compressed, ~1-2 min at vivi's ~30 MB/s uplink.
#   push_8x.sh <box> [stage=/data3/venkatavks/arl_stage]
set -u
BOX=${1:?box}
S=${2:-/data3/venkatavks/arl_stage}
SSH=(ssh -F "$HOME/.brev/ssh_config" -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o LogLevel=ERROR "$BOX")
log() { echo "$(date '+%F %T') $*"; }

until "${SSH[@]}" 'test -e /data/logs/ZSTD_OK' 2>/dev/null; do log "waiting for the box (/data, zstd)"; "$HOME/bin/brev" refresh > /dev/null 2>&1; sleep 20; done
T0=$(date +%s)
push() {
  for try in 1 2 3; do
    "${SSH[@]}" 'cd /data && zstd -dc | tar -x' < "$1" && return 0
    log "retry $try: $1"; sleep 5
  done
  return 1
}
"${SSH[@]}" 'cd /data && xargs -d "\n" mkdir -p' < "$S/lean/dirs.txt" || exit 1
FAIL=0
for f in "$S"/lean/*.tar.zst; do push "$f" & done
for j in $(jobs -p); do wait "$j" || FAIL=1; done
[ $FAIL = 0 ] || { log "a shard failed to push"; exit 1; }
"${SSH[@]}" 'cat > /data/lean_files.sha256' < "$S/lean/files.sha256" || exit 1
tar -C "$S" -cf - datasets | "${SSH[@]}" 'tar -C /data -xf -' || exit 1
"${SSH[@]}" 'cd /data && sha256sum -c --quiet - && touch LEAN_PUSHED' < "$S/datasets.sha256" || { log "dataset checksums differ"; exit 1; }
log "pushed in $(( $(date +%s) - T0 ))s"
