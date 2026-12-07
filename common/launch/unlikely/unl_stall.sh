#!/bin/bash
# Stall/death watcher for the unlikeliness run on arl-unl: every 5 min logs the last step and the relay ports,
# restarts the relay loop if it is gone; if metrics.jsonl has not changed for 45 min while the supervisor is alive,
# kills the trainer's process group so supervise.sh resumes from the checkpoint; logs DEAD when the chain is gone
# without WINDOW_DONE. touch ~/run/unl.STOP to end it.
B="ssh -F $HOME/.brev/ssh_config -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR arl-unl"
while [ ! -e $HOME/run/unl.STOP ]; do
  pgrep -f "bash $HOME/run/unl_tunnel.sh" > /dev/null || { setsid nohup bash $HOME/run/unl_tunnel.sh >> $HOME/run/unl_tunnel.log 2>&1 < /dev/null & echo "$(date '+%F %T') restarted unl_tunnel"; }
  out=$($B 'R=/data/runs/ttrl_unlikely_s200; M=$R/metrics.jsonl; age=$(( $(date +%s) - $(stat -c %Y $M 2>/dev/null || stat -c %Y $R/config.json) ));
    sup=$(pgrep -f "supervise.sh common/configs/ttrl_minif2f_unlikely" | head -1); ports=$(ss -ltn | grep -cE ":5006[23] ");
    echo "age=$age sup=${sup:-none} ports=$ports $(tail -1 $M 2>/dev/null | python3 -c "import json,sys; m=json.loads(sys.stdin.read()); print(m[\"step\"], m[\"coverage\"], m[\"coverage_free\"], round(m[\"samples_per_problem\"]), round(m[\"base_cov_matched\"],1), round(m[\"t_step\"]))" 2>/dev/null)";
    [ -e /data/logs/WINDOW_DONE ] && echo WINDOW_DONE; [ -e /data/logs/WINDOW_FAILED ] && echo WINDOW_FAILED;
    W=$(cat /data/logs/window.pid 2>/dev/null); [ -n "$W" ] && ! kill -0 $W 2>/dev/null && [ ! -e /data/logs/WINDOW_DONE ] && echo DEAD;
    if [ -n "$sup" ] && [ $age -gt 2700 ] && [ -s $R/trainer.pid ]; then kill -9 -- -$(cat $R/trainer.pid) && echo "killed stalled trainer $(cat $R/trainer.pid)"; fi' 2>&1 | tr '\n' ' ')
  echo "$(date '+%F %T') $out"
  sleep 300
done
