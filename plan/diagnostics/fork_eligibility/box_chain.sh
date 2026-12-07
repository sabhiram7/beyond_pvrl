#!/bin/bash
# On arl-a100: fork continuations (m=8) for the go/no-go, 8 fresh whole samples per all-fail problem as the
# control, then the 50-step all-linear LoRA check under the supervisor.
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/fork
mkdir -p $O
python -m common.eval_generate --data /data/outputs/prompts.jsonl --fmt train --n 8 --seed 21 \
  --temperature 0.9 --top_p 1.0 --out $O/fork.jsonl.gz > $O/gen.log 2>&1
python -c "
import json; ids=set(json.load(open('/data/outputs/all_fail_ids.json')))
open('$O/af_prompts.jsonl','w').writelines(l for l in open('/data/datasets/train_10k.jsonl') if json.loads(l)['id'] in ids)"
python -m common.eval_generate --data $O/af_prompts.jsonl --fmt train --n 8 --seed 21 \
  --temperature 0.9 --top_p 1.0 --out $O/control.jsonl.gz >> $O/gen.log 2>&1
touch $O/GEN_DONE
export ARL_LEAN_WORKERS=10 OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash common/launch/supervise.sh common/configs/pvrl_alllin.json /data/runs/pvrl_alllin_s0 --max_steps 50 \
  --set timeout_calib=0.134
touch $O/CHAIN_DONE
