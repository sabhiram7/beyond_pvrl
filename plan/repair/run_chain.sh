# Repair pilot on vivi: generate repairs on GPU 0 (arl_hard venv_gpu with vLLM), then verify each variant
# with 10 Lean workers at 60 s. Never time-limit eval_verify: killing it orphans REPLs.
W=/data3/venkatavks/arl_tmp/repair
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=$W/ARL_Project CUDA_VISIBLE_DEVICES=0 VLLM_NO_USAGE_STATS=1 HF_HOME=$W/hf
cd $PYTHONPATH
G=/data3/venkatavks/arl_hard/venv_gpu/bin/python
gen() { [ -s $W/work/repairs_$1.jsonl.gz ] || $G -m plan.repair.generate --work $W/work --variant $1 --r_mid $2 --r_rare $3 --out $W/work/repairs_$1.jsonl.gz || exit 1; }
gen first 2 4
gen all 1 2
gen resume 1 2
echo GEN_DONE $(date +%T)
for v in first all resume; do
  ARL_LEAN_WORKERS=10 python -m common.eval_verify --timeout 60 --chunk 500 --verify_only \
    --samples $W/work/repairs_$v.jsonl.gz --out $W/work/verify_$v.jsonl --problems 244
  echo VERIFIED $v $(date +%T)
done
python -m plan.repair.report --work $W/work --variants first all resume --out $W/work/report.json
echo ALL_DONE
