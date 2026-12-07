#!/bin/bash
# Held-out unlikeliness run on arl-unl2: rare_s1's recipe plus credit_args {"unlikeliness": 0.25}, stopped at step 600.
#   launch.sh smoke -> 3 steps into /data/runs/rare_unlikely_smoke (pid printed)
#   launch.sh run   -> detached chain: supervised run to step 600, then n=64 MiniF2F-test and ProofNet-test generation
#                      of step 600 (E1, T 1, top-p .95, seed 11, as rare_s1) into /data/outputs; ends with
#                      /data/logs/WINDOW_DONE (watch_8x.sh then pulls and deletes the box) or WINDOW_FAILED.
cd /data/ARL_Project && . /data/env.sh && . /data/hu_env.sh
C=common/configs/grpo_rare_unlikely.json
if [ "$1" = smoke ]; then
  R=/data/runs/rare_unlikely_smoke; mkdir -p $R
  setsid nohup python -m common.trainer --config $C --run_dir $R --max_steps 3 > $R/train.log 2>&1 < /dev/null &
  echo $!; exit 0
fi
[ "$1" = run ] || exit 2
rm -f /data/logs/WINDOW_FAILED
setsid nohup bash -c '
  echo $$ > /data/logs/window.pid
  R=/data/runs/rare_unlikely_s1
  bash common/launch/supervise.sh '$C' $R --max_steps 600 >> /data/logs/hu_supervise.log 2>&1
  [ -e $R/STOPPED ] || [ -e $R/DONE ] || { echo "$(date) run did not finish" > /data/logs/WINDOW_FAILED; exit 1; }
  AD=$R/ckpt/step_00600; mkdir -p /data/outputs; echo $AD > /data/outputs/HU_ADAPTER
  for ds in minif2f proofnet; do
    python -m common.eval_generate --data /data/datasets/ds/$ds.jsonl --split test --fmt E1 --n 64 --seed 11 \
      --model /data/models/STP_model_Lean_0320 --adapter $AD --out /data/outputs/hu_$ds.tmp.gz >> /data/logs/hu_final_gen.log 2>&1 \
      && mv /data/outputs/hu_$ds.tmp.gz /data/outputs/hu_$ds.jsonl.gz || { echo "$(date) gen $ds failed" > /data/logs/WINDOW_FAILED; exit 1; }
  done
  touch /data/logs/WINDOW_DONE
' > /data/logs/hu_chain.log 2>&1 < /dev/null &
sleep 2; cat /data/logs/window.pid
