#!/bin/bash
# ProofNet-test half of the interim strategy eval: splits the already generated samples in two, verifies them
# strict 60 s with two clients on the vivi Lean pool (127.0.0.1:50061), scores against the 8x results.
#   strategy_interim_pn.sh <step, e.g. 600>
set -eu
STEP=$(printf %05d "$1")
. /data3/venkatavks/arl_tmp/env.sh
cd /data3/venkatavks/arl_tmp/ARL_strat
O=/data3/venkatavks/arl_outputs/strategy
E8=/data3/venkatavks/arl_outputs/8x/outputs/eval
S=$O/step_${STEP}_proofnet.jsonl.gz
python - $S $O/step_${STEP}_pn_a.jsonl.gz $O/step_${STEP}_pn_b.jsonl.gz <<'PY'
import gzip, json, sys
from common.passk import problem_keys
rows = [json.loads(x) for x in gzip.open(sys.argv[1], "rt")]
keys = problem_keys(rows)
half = set(sorted(set(keys))[::2])
for path, want in ((sys.argv[2], True), (sys.argv[3], False)):
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r, k in zip(rows, keys) if (k in half) == want)
PY
export ARL_LEAN_SERVER=127.0.0.1:50061
for p in a b; do
  python -m common.eval_verify --timeout 60 --chunk 1000 --samples $O/step_${STEP}_pn_$p.jsonl.gz \
    --out $O/verify_step_${STEP}_pn_$p.jsonl --problems 186 --verify_only > $O/verify_step_${STEP}_pn_$p.log 2>&1 &
done
wait
STRAT_DS=proofnet python -m common.launch.strategy_interim $E8 $S $O/verify_step_${STEP}_pn_a.jsonl $O/verify_step_${STEP}_pn_b.jsonl > $O/score_step_${STEP}_proofnet.json
touch $O/step_${STEP}_pn.DONE
