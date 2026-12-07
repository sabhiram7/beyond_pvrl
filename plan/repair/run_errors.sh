# Runs on vivi: Lean errors for the pilot parents, 10 workers at 60 s.
source /data3/venkatavks/arl_tmp/env.sh
export PYTHONPATH=/data3/venkatavks/arl_tmp/repair/ARL_Project ARL_LEAN_WORKERS=10
cd $PYTHONPATH
python -m plan.repair.errors --parents ../work/parents.jsonl --audit /data3/venkatavks/arl_tmp/failure_audit/results.jsonl --out ../work/errors.jsonl
