#!/bin/bash
# Runs on vivi: generates the opener-test samples on GPU 0, then verifies them shard by shard with the free
# Lean slots. Skips generation if the shards already exist.
#   run_chain.sh <work dir>
W=$1
source $W/genenv.sh
if [ ! -s $W/work/samples/shard7.jsonl.gz ]; then
  $G -m plan.diagnostics.opener_test.generate --problems $W/work/problems.jsonl --n 16 --free_n 384 \
    --out_dir $W/work/samples || exit 1
fi
echo "GEN_DONE $(date +%T)"
bash $PYTHONPATH/plan/diagnostics/opener_test/verify_driver.sh $W/work/samples $W/work/verify.jsonl 12
