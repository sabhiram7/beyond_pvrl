#!/bin/bash
# Lean relays for the unlikeliness run on arl-unl (own ports and socket): arl-unl 127.0.0.1:50062 -> vivi pool
# 127.0.0.1:50061, and arl-unl 127.0.0.1:50063 -> ~/run/unl_cpu2.sock -> arl-cpu2 127.0.0.1:50051.
# touch ~/run/unl.STOP to end it.
O="-F $HOME/.brev/ssh_config -o ControlMaster=no -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -N"
S=$HOME/run/unl_cpu2.sock
loop() { while [ ! -e $HOME/run/unl.STOP ]; do ssh $O "$@"; echo "$(date '+%F %T') $1 $2 exited, restarting"; sleep 10; done; }
loop -R 127.0.0.1:50062:127.0.0.1:50061 arl-unl &
loop -L $S:127.0.0.1:50051 arl-cpu2 &
sleep 5
loop -R 127.0.0.1:50063:$S arl-unl &
wait
