#!/bin/bash
# Runs on vivi next to common/launch/dsp_strategy.sh: keeps the reverse Lean forward to arl-eval up, logs STALL when
# the trainer log stops moving and the GPU sits idle for 30 min, pulls each eval sample file as it lands, stops the box once
# GEN_DONE is pulled, then verifies (strict 60 s, vivi pool) and scores against the scout base.
#   dsp_post.sh   (log: ~/logs/dsp_post.log)
set -u
. /data3/venkatavks/arl_tmp/env.sh
W=/data3/venkatavks/arl_tmp/ARL_dsp
O=/data3/venkatavks/arl_outputs/dsp_strategy
B=/data3/venkatavks/arl_tmp/model_scout
G=(ssh -o ControlPath=none -o ConnectTimeout=30 -o BatchMode=yes arl-eval)
RUN=/data/runs/dsp_strategy_s0
mkdir -p $O
log() { echo "$(date '+%F %T') $*"; }
tunnel() {
  pgrep -f "R 127.0.0.1:50052:127.0.0.1:50061 arl-eval" > /dev/null && return
  ssh -f -N -o ControlPath=none -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:50052:127.0.0.1:50061 arl-eval && log "tunnel up"
}
score() {
  local ds=$1 n=244 base=$B/dsp2_minif2f.jsonl.gz
  [ $ds = proofnet ] && { n=186; base=$B/dsp2_proofnet_fixed.jsonl.gz; }
  (cd $W && PYTHONPATH=$W ARL_LEAN_SERVER=127.0.0.1:50061 ARL_LEAN_LOCAL_WORKERS=0 python -m common.eval_verify \
    --timeout 60 --chunk 1000 --samples $O/dsp_strategy_$ds.jsonl.gz --out $O/verify_$ds.jsonl --problems $n \
    > $O/verify_$ds.log 2>&1 && PYTHONPATH=$W python -m common.launch.dsp_score $n $base $B/verify_dsp2_$ds.jsonl.gz \
    $O/dsp_strategy_$ds.jsonl.gz $O/verify_$ds.jsonl > $O/score_$ds.json) && log "SCORED $ds" || log "VERIFY_FAILED $ds"
}
last=""; since=$(date +%s)
while true; do
  st=$(timeout 60 $HOME/bin/brev ls 2>/dev/null | awk '$1=="arl-eval"{print $2}')
  if [ "$st" = RUNNING ]; then
    tunnel
    info=$(timeout 60 "${G[@]}" "stat -c %Y $RUN/train.log 2>/dev/null || echo 0; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; ls /data/samples/dsp 2>/dev/null; ls $RUN | grep -E 'DONE|STOPPED|ABORT|FAILED'" 2>/dev/null)
    m=$(echo "$info" | head -1)
    util=$(echo "$info" | sed -n 2p)
    [ -n "$m" ] && [ "$m" != "$last" ] && { last=$m; since=$(date +%s); }
    [ "${util:-0}" -gt 20 ] 2>/dev/null && since=$(date +%s)
    if ! echo "$info" | grep -q GEN_DONE && [ $(( $(date +%s) - since )) -gt 1800 ]; then
      log "STALL train.log unchanged for $(( ($(date +%s) - since) / 60 )) min"
    fi
    echo "$info" | grep -qxE 'ABORT|CHAIN_FAILED' && log "FAILED: $(echo $info | tr '\n' ' ')"
    for ds in minif2f proofnet; do
      f=dsp_strategy_$ds.jsonl.gz
      if echo "$info" | grep -qx "$f" && ! [ -s $O/$f ]; then
        scp -q -o ControlPath=none arl-eval:/data/samples/dsp/$f $O/$f.tmp && mv $O/$f.tmp $O/$f && log "pulled $f" && { score $ds & }
      fi
    done
    if echo "$info" | grep -q GEN_DONE; then
      timeout 60 "${G[@]}" "touch /data/samples/dsp/PULLED"
      $HOME/bin/brev stop arl-eval && log "BOX_STOPPED"
      break
    fi
  fi
  sleep 300
done
wait
log "POST_DONE"
