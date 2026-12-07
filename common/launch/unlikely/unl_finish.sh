#!/bin/bash
# Ends the unlikeliness run at checkpoint $1 (default 140): waits for ckpt/step_<N> and metrics step N, kills the
# trainer, resumes with --max_steps N so the trainer itself writes STOPPED, then generates n=64 on MiniF2F-test and
# ProofNet-test from that checkpoint (E1, T 1, top-p .95, seed 11, as for ttrl_s200) into /data/outputs and writes
# /data/logs/WINDOW_DONE for watch_8x.sh (final checksummed pull, then delete).
N=${1:-140}
echo $$ > /data/logs/window.pid
cd /data/ARL_Project && . /data/env.sh && . /data/unl_env.sh
R=/data/runs/ttrl_unlikely_s200; C=common/configs/ttrl_minif2f_unlikely.json; S=$(printf %05d $N)
until [ -d $R/ckpt/step_$S ] && grep -q "\"step\": $N," $R/metrics.jsonl; do sleep 20; done
sleep 30
TP=$(pgrep -f "common.trainer --config $C --run_dir $R" | head -1)
[ -n "$TP" ] && { kill -9 -- -$TP 2>/dev/null || kill -9 $TP; }
sleep 15
echo "$(date) stopping at $N" >> $R/supervise.log
python -m common.trainer --config $C --run_dir $R --max_steps $N >> $R/train.log 2>&1
[ -e $R/STOPPED ] || { echo "$(date) no STOPPED" > /data/logs/WINDOW_FAILED; exit 1; }
AD=$R/ckpt/step_$S; mkdir -p /data/outputs; echo $AD > /data/outputs/UNL_ADAPTER
for ds in minif2f proofnet; do
  python -m common.eval_generate --data /data/datasets/ds/$ds.jsonl --split test --fmt E1 --n 64 --seed 11 \
    --model /data/models/STP_model_Lean_0320 --adapter $AD --out /data/outputs/unl_$ds.tmp.gz >> /data/logs/unl_final_gen.log 2>&1 \
    && mv /data/outputs/unl_$ds.tmp.gz /data/outputs/unl_$ds.jsonl.gz || { echo "$(date) gen $ds failed" > /data/logs/WINDOW_FAILED; exit 1; }
done
touch /data/logs/WINDOW_DONE
