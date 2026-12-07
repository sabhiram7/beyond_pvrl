# Queue job: closer-portfolio rows on the base eval (Lean only, the GPU stays idle).
E=${EVAL_DIR:-/data/outputs/eval}
until [ -e $E/base.EVAL_DONE ]; do sleep 60; done
[ -e $E/base_closer.EVAL_DONE ] && exit 0
python -m plan.baselines.closer_infer --eval_dir $E --source base --name base_closer
