#!/bin/bash
# Interim eval of one strategy_s0 adapter on vivi GPU 0: copies the adapter from the local run dir, generates MiniF2F-test
# (n=64, T=1, top-p .95, E1 plain prompts, seed 11 like the 8x evals), verifies strict 60 s with two clients
# through the arl-cpu2 pool forward on 127.0.0.1:50057, scores against the 8x results.
#   strategy_interim.sh <step, e.g. 200>
set -eu
STEP=$(printf %05d "$1")
. /data3/venkatavks/arl_tmp/env.sh
cd /data3/venkatavks/arl_tmp/ARL_strat
O=/data3/venkatavks/arl_outputs/strategy
E8=/data3/venkatavks/arl_outputs/8x/outputs/eval
AD=$O/step_$STEP
S=$O/step_${STEP}_minif2f.jsonl.gz
SRC=$O/runs/strategy_s0/adapters/step_$STEP
G="ssh -o ControlPath=none arl-eval"
mkdir -p $AD
[ -s $AD/adapter_model.safetensors ] || cp $SRC/* $AD/
if ! [ -s $S ]; then
  $G "mkdir -p /data/adapters/step_$STEP /data/samples"
  scp -o ControlPath=none $AD/* arl-eval:/data/adapters/step_$STEP/
  $G "cd /data/ARL_Project && . /data/env.sh && python -m common.eval_generate --data /data/datasets/ds/minif2f.jsonl --split test \\
    --fmt E1 --n 64 --seed 11 --model /data/models/STP_model_Lean_0320 --adapter /data/adapters/step_$STEP --out /data/samples/step_$STEP.tmp.gz \\
    > /data/logs/gen_step_$STEP.log 2>&1 && mv /data/samples/step_$STEP.tmp.gz /data/samples/step_$STEP.jsonl.gz"
  scp -o ControlPath=none arl-eval:/data/samples/step_$STEP.jsonl.gz $S.tmp.gz && mv $S.tmp.gz $S
fi
python - $S $O/step_${STEP}_a.jsonl.gz $O/step_${STEP}_b.jsonl.gz <<'PY'
import gzip, json, sys
from common.passk import problem_keys
rows = [json.loads(x) for x in gzip.open(sys.argv[1], "rt")]
keys = problem_keys(rows)
order = sorted(set(keys))
half = set(order[::2])
for path, want in ((sys.argv[2], True), (sys.argv[3], False)):
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r, k in zip(rows, keys) if (k in half) == want)
PY
export ARL_LEAN_SERVER=127.0.0.1:50061
for p in a b; do
  python -m common.eval_verify --timeout 60 --chunk 1000 --samples $O/step_${STEP}_$p.jsonl.gz \
    --out $O/verify_step_${STEP}_$p.jsonl --problems 244 --verify_only > $O/verify_step_${STEP}_$p.log 2>&1 &
done
wait
python -m common.launch.strategy_interim $E8 $S $O/verify_step_${STEP}_a.jsonl $O/verify_step_${STEP}_b.jsonl > $O/score_step_${STEP}.json
touch $O/step_$STEP.DONE
