# Queue job (common/launch/queue_worker.sh, gets $GPU): base + fork-at-inference at matched calls.
E=${EVAL_DIR:-/data/outputs/eval}
until [ -e $E/base.EVAL_DONE ]; do sleep 60; done
[ -e $E/base_forkinf.EVAL_DONE ] && exit 0
CUDA_VISIBLE_DEVICES=$GPU python -m plan.baselines.fork_infer --eval_dir $E --source base --name base_forkinf
