#!/bin/bash
# Lean relays for the held-out unlikeliness run: arl-unl2 127.0.0.1:50072 -> vivi pool 127.0.0.1:50071, and, when
# ~/run/hu_cpu2.ON exists, arl-unl2 127.0.0.1:50073 -> ~/run/hu_cpu2.sock -> arl-cpu2 127.0.0.1:50051.
# touch ~/run/hu.STOP to end it.
O="-F $HOME/.brev/ssh_config -o ControlMaster=no -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -N"
S=$HOME/run/hu_cpu2.sock
loop() { while [ ! -e $HOME/run/hu.STOP ]; do ssh $O "$@"; echo "$(date '+%F %T') $1 $2 exited, restarting"; sleep 10; done; }
loop -R 127.0.0.1:50072:127.0.0.1:50071 arl-unl2 &
if [ -e $HOME/run/hu_cpu2.ON ]; then
  loop -L $S:127.0.0.1:50051 arl-cpu2 &
  sleep 5
  loop -R 127.0.0.1:50073:$S arl-unl2 &
fi
wait
