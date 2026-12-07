#!/bin/bash
# Unlikeliness ablation of ttrl_s200 on arl-unl.
#   unl_launch.sh smoke -> 3 steps into /data/runs/ttrl_unlikely_smoke (foreground pid printed)
#   unl_launch.sh run   -> detached chain: supervised run, then n=64 MiniF2F-test generation of the last checkpoint
#                          (E1, T 1, top-p .95, seed 11, as for ttrl_s200) into /data/outputs; ends with
#                          /data/logs/WINDOW_DONE (watch_8x.sh then pulls and deletes the box) or WINDOW_FAILED.
cd /data/ARL_Project && . /data/env.sh && . /data/unl_env.sh
C=common/configs/ttrl_minif2f_unlikely.json
if [ "$1" = smoke ]; then
  R=/data/runs/ttrl_unlikely_smoke; mkdir -p $R
  setsid nohup python -m common.trainer --config $C --run_dir $R --max_steps 3 > $R/train.log 2>&1 < /dev/null &
  echo $!; exit 0
fi
[ "$1" = run ] || exit 2
rm -f /data/logs/WINDOW_FAILED
setsid nohup bash -c '
  echo $$ > /data/logs/window.pid
  R=/data/runs/ttrl_unlikely_s200
  bash common/launch/supervise.sh '$C' $R >> /data/logs/unl_supervise.log 2>&1
  [ -e $R/DONE ] || { echo "$(date) run did not finish" > /data/logs/WINDOW_FAILED; exit 1; }
  AD=$(ls -d $R/ckpt/step_* | tail -1); echo "adapter $AD" > /data/logs/unl_final_gen.log; mkdir -p /data/outputs
  python -m common.eval_generate --data /data/datasets/ds/minif2f.jsonl --split test --fmt E1 --n 64 --seed 11 \
    --model /data/models/STP_model_Lean_0320 --adapter $AD --out /data/outputs/unl_minif2f.tmp.gz >> /data/logs/unl_final_gen.log 2>&1 \
    && mv /data/outputs/unl_minif2f.tmp.gz /data/outputs/unl_minif2f.jsonl.gz && echo $AD > /data/outputs/UNL_ADAPTER \
    && touch /data/logs/WINDOW_DONE || echo "$(date) final gen failed" > /data/logs/WINDOW_FAILED
' > /data/logs/unl_chain.log 2>&1 < /dev/null &
sleep 2; cat /data/logs/window.pid
