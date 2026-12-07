# Queue job: ours_s0 + fork-at-inference, forking ours_s0's eval samples with its own final adapter.
E=${EVAL_DIR:-/data/outputs/eval}
R=/data/runs/ours_s0
until [ -e $E/ours_s0.EVAL_DONE ] || [ -e $R/CHAIN_FAILED ]; do sleep 60; done
[ -e $E/ours_s0.EVAL_DONE ] || exit 1
[ -e $E/ours_s0_forkinf.EVAL_DONE ] && exit 0
AD=$(ls -d $R/adapters/step_* | sort -t_ -k2 -n | tail -1)
CUDA_VISIBLE_DEVICES=$GPU python -m plan.baselines.fork_infer --eval_dir $E --source ours_s0 \
  --name ours_s0_forkinf --adapter "$AD"
