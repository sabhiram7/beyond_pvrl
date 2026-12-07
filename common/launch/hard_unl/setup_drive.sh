#!/bin/bash
# Runs on vivi: sets arl-unl2 up like arl-unl (box_init_8x, venv, model from HF, Lean and datasets push) with the
# arl-unl tree plus grpo_rare_unlikely.json. Ends with SETUP_OK on the box.
set -u
B=arl-unl2; ST=/data3/venkatavks/arl_tmp/hard_unl/box
SSH=(ssh -F $HOME/.brev/ssh_config -o BatchMode=yes -o ConnectTimeout=20 -o ControlPath=none -o LogLevel=ERROR $B)
SCP=(scp -F $HOME/.brev/ssh_config -o BatchMode=yes -o ControlPath=none -o LogLevel=ERROR -q)
log() { echo "$(date '+%F %T') $*"; }
until "${SSH[@]}" true 2>/dev/null; do $HOME/bin/brev refresh > /dev/null 2>&1; sleep 30; done
"${SSH[@]}" 'bash -s' < /data3/venkatavks/arl_tmp/box_init_8x.sh || { log "init failed"; exit 1; }
"${SCP[@]}" $ST/ARL_unl.tgz $ST/unl_box_setup.sh $ST/hu_env.sh $ST/lean_backends.txt $ST/launch.sh $B:/data/ || exit 1
"${SSH[@]}" 'chmod +x /data/launch.sh; GPUS=1 setsid nohup bash /data/unl_box_setup.sh > /data/logs/setup.log 2>&1 < /dev/null & echo started'
bash $HOME/bin/push_8x.sh $B || { log "push failed"; exit 1; }
"${SSH[@]}" 'md5sum /data/datasets/train_rare.jsonl'
until "${SSH[@]}" 'ls /data/logs/SETUP_OK /data/logs/SETUP_FAILED 2>/dev/null'; do sleep 30; done
"${SSH[@]}" 'tail -12 /data/logs/setup.log'
log "drive done"
