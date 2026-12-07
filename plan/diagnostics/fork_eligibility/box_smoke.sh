#!/bin/bash
# On arl-a100, after box_chain.sh: waits for the LoRA check to finish, then (only if GO was touched by the
# go/no-go) runs the self-test, a 30-step smoke of our fork method and a 3-step random-fork smoke.
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/fork
while [ ! -e $O/CHAIN_DONE ]; do sleep 30; done
while [ ! -e $O/GO ] && [ ! -e $O/NOGO ]; do sleep 30; done
[ -e $O/NOGO ] && exit 0
python -m pytest -q -p no:cacheprovider plan/tests/test_fork.py common/tests/test_fork_phase.py > $O/selftest.log 2>&1 || exit 1
export ARL_LEAN_WORKERS=10 OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash common/launch/supervise.sh common/configs/ours.json /data/runs/smoke_ours --max_steps 30 --set timeout_calib=0.134
bash common/launch/supervise.sh common/configs/ours.json /data/runs/smoke_randfork --max_steps 3 \
  --set timeout_calib=0.134 'fork={"spec":"plan.fork:factory","m":4,"mode":"random","max_certify":2,"prefix_value":"pos","w":1.0}'
touch $O/SMOKE_DONE
