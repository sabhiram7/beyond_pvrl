# Extension: repair on the 93 MiniF2F problems with 0/1024 fresh passes. Waits for the main chain so the
# pilot never holds more than 10 REPLs, then errors (Lean) -> generate (GPU 0) -> verify (Lean) -> report.
W=/data3/venkatavks/arl_tmp/repair; N=$W/never
until grep -q ALL_DONE $W/work/chain.log; do sleep 30; done
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=$W/ARL_Project CUDA_VISIBLE_DEVICES=0 VLLM_NO_USAGE_STATS=1 HF_HOME=$W/hf ARL_LEAN_WORKERS=10
cd $PYTHONPATH
python -m plan.repair.pick --eval_dir /data3/venkatavks/arl_outputs/8x/outputs/eval --ceiling_dir /data3/venkatavks/arl_tmp/ceiling_test --out_dir $N --never 16 || exit 1
python -m plan.repair.errors --parents $N/parents.jsonl --audit /data3/venkatavks/arl_tmp/failure_audit/results.jsonl --out $N/errors.jsonl || exit 1
until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ]; do echo gpu0 busy; sleep 60; done
/data3/venkatavks/arl_hard/venv_gpu/bin/python -m plan.repair.generate --work $N --variant first --r_mid 2 --out $N/repairs_first.jsonl.gz || exit 1
python -m common.eval_verify --timeout 60 --chunk 500 --verify_only --samples $N/repairs_first.jsonl.gz --out $N/verify_first.jsonl --problems 244
python -m plan.repair.report --work $N --variants first --out $N/report.json
echo NEVER_DONE
