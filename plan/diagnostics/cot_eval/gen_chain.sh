#!/bin/bash
# Runs on arl-eval: generates CoT-prompted MiniF2F-test samples (n=64, T=1, top-p .95, seed 11, DS-Prover-V1.5 CoT
# instruction) for base, strategy_s0 step 200 and pvrl_s0 final, one after another. Feed it with
#   ssh arl-eval 'bash -s' < gen_chain.sh <max_tokens>
set -eu
MAXTOK=${1:-3072}
. /data/env.sh
cd /data/ARL_Project
mkdir -p /data/samples/cot /data/logs
for m in base step_00200 pvrl_s0_416; do
  out=/data/samples/cot/${m}_minif2f.jsonl.gz
  [ -s $out ] && continue
  ad=(); [ $m = base ] || ad=(--adapter /data/adapters/$m)
  python -m common.eval_generate --data /data/datasets/ds/minif2f.jsonl --split test --fmt E1 --n 64 --seed 11 \
    --max_tokens $MAXTOK --prompt_format cot --model /data/models/STP_model_Lean_0320 "${ad[@]}" \
    --out $out.tmp > /data/logs/cot_gen_$m.log 2>&1
  mv $out.tmp $out
done
touch /data/samples/cot/ALL.DONE
