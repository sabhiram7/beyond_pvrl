#!/bin/bash
# Runs on vivi: waits for arl-unl, sets it up like arl-eval (box_init_8x, venv, model from HF, Lean push) with the
# ttrl+unlikeliness tree, the ttrl datasets and the strategy step-200 adapter. Ends with SETUP_OK on the box.
set -u
B=arl-unl; ST=/data3/venkatavks/arl_tmp/unl/box
SSH=(ssh -F $HOME/.brev/ssh_config -o BatchMode=yes -o ConnectTimeout=20 -o ControlPath=none -o LogLevel=ERROR $B)
SCP=(scp -F $HOME/.brev/ssh_config -o BatchMode=yes -o ControlPath=none -o LogLevel=ERROR -q)
log() { echo "$(date '+%F %T') $*"; }
until "${SSH[@]}" true 2>/dev/null; do log "waiting: $(brev ls 2>/dev/null | awk '$1=="arl-unl"{print $2, $4}')"; brev refresh > /dev/null 2>&1; sleep 30; done
log "box reachable"
"${SSH[@]}" 'bash -s' < /data3/venkatavks/arl_tmp/box_init_8x.sh || { log "init failed"; exit 1; }
"${SCP[@]}" $ST/ARL_unl.tgz $ST/unl_box_setup.sh $ST/unl_env.sh $ST/lean_backends.txt $ST/unl_launch.sh $B:/data/ || exit 1
"${SSH[@]}" 'chmod +x /data/unl_launch.sh; GPUS=1 setsid nohup bash /data/unl_box_setup.sh > /data/logs/setup.log 2>&1 < /dev/null & echo started'
bash $HOME/bin/push_8x.sh $B || { log "push failed"; exit 1; }
"${SSH[@]}" 'tar -C /data -xzf -' < $ST/ttrl_ds.tgz || exit 1
"${SSH[@]}" 'mkdir -p /data/adapters/strategy_s0_step200'
"${SCP[@]}" /data3/venkatavks/arl_outputs/strategy/step_00200/* $B:/data/adapters/strategy_s0_step200/ || exit 1
"${SSH[@]}" 'md5sum /data/adapters/strategy_s0_step200/adapter_model.safetensors /data/datasets/ttrl_*counts.json /data/datasets/strategy_menu.json'
until "${SSH[@]}" 'ls /data/logs/SETUP_OK /data/logs/SETUP_FAILED 2>/dev/null'; do sleep 30; done
"${SSH[@]}" 'tail -12 /data/logs/setup.log; nproc; free -g | sed -n 2p; nvidia-smi -L'
log "drive done"
