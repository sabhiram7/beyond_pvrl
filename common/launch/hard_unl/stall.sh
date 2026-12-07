#!/bin/bash
# Stall/death watcher for the held-out unlikeliness run on arl-unl2: every 5 min logs the last step, its timings and
# the relay port; restarts the relay loop if gone; if metrics.jsonl has not changed for 45 min while the supervisor
# lives, kills the trainer's process group so supervise.sh resumes from the checkpoint; logs ABORT, DEAD,
# WINDOW_DONE/FAILED. touch ~/run/hu.STOP to end it.
B="ssh -F $HOME/.brev/ssh_config -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR arl-unl2"
while [ ! -e $HOME/run/hu.STOP ]; do
  pgrep -f "bash $HOME/run/hu_tunnel.sh" > /dev/null || { setsid nohup bash $HOME/run/hu_tunnel.sh >> $HOME/run/hu_tunnel.log 2>&1 < /dev/null & echo "$(date '+%F %T') restarted tunnel"; }
  out=$($B 'R=/data/runs/rare_unlikely_s1; M=$R/metrics.jsonl; age=$(( $(date +%s) - $(stat -c %Y $M 2>/dev/null || stat -c %Y $R/config.json) ));
    sup=$(pgrep -f "supervise.sh common/configs/grpo_rare_unlikely" | head -1); ports=$(ss -ltn | grep -cE ":5007[23] ");
    echo "age=$age sup=${sup:-none} ports=$ports $(tail -1 $M 2>/dev/null | python3 -c "import json,sys; m=json.loads(sys.stdin.read()); print(m[\"step\"], round(m[\"reward\"],3), round(m[\"kl\"],3), round(m[\"t_step\"]), round(m[\"t_verify\"]))" 2>/dev/null)";
    [ -e $R/ABORT ] && echo "ABORT $(cat $R/ABORT)"; [ -e /data/logs/WINDOW_DONE ] && echo WINDOW_DONE; [ -e /data/logs/WINDOW_FAILED ] && echo WINDOW_FAILED;
    W=$(cat /data/logs/window.pid 2>/dev/null); [ -n "$W" ] && ! kill -0 $W 2>/dev/null && [ ! -e /data/logs/WINDOW_DONE ] && echo DEAD;
    if [ -n "$sup" ] && [ $age -gt 2700 ] && [ -s $R/trainer.pid ]; then kill -9 -- -$(cat $R/trainer.pid) && echo "killed stalled trainer $(cat $R/trainer.pid)"; fi' 2>&1 | tr '\n' ' ')
  echo "$(date '+%F %T') $out"
  sleep 300
done
