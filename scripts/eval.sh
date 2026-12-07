#!/bin/bash
# Evaluates one model on MiniF2F-test and ProofNet-test with the settings behind every reported number: E1 prompts,
# n=64 samples per problem, T 1.0, top-p 0.95, seed 11, then strict verification at 60 s and
# the score (share of each problem's samples that pass, averaged over problems).
# Writes <eval>/<name>_<ds>.jsonl.gz (samples), <eval>/verify_<name>.jsonl (verdicts), <eval>/summary_<name>_<ds>.txt.
# Generation is skipped for a dataset whose samples exist; verification resumes from the verdict cache.
# EVAL_GEN_ONLY=1 stops after generation (verify elsewhere with the same eval_verify command).
#   scripts/eval.sh <name> [adapter_dir]        e.g. scripts/eval.sh base; scripts/eval.sh ours /data/runs/final_s0/adapters/step_00600
set -u
NAME=$1; AD=${2:-}
E=${EVAL_DIR:-/data/outputs/eval}
D=${DATA_DIR:-/data/datasets/ds}
N=${EVAL_N:-64}
SEED=${EVAL_SEED:-11}
FMT=${EVAL_FMT:-E1}
mkdir -p "$E"
for ds in minif2f proofnet; do
  out=$E/${NAME}_$ds.jsonl.gz
  [ -s "$out" ] && continue
  python -m common.eval_generate --data "$D/$ds.jsonl" --split test --fmt "$FMT" --n "$N" --seed "$SEED" \
    ${AD:+--adapter "$AD"} ${EVAL_MODEL:+--model "$EVAL_MODEL"} --out "$out.tmp.gz" && mv "$out.tmp.gz" "$out" || exit 1
done
[ "${EVAL_GEN_ONLY:-0}" = 1 ] && exit 0
for ds in minif2f proofnet; do
  n=244; [ $ds = proofnet ] && n=186
  python -m common.eval_verify --timeout "${EVAL_TIMEOUT:-60}" --samples "$E/${NAME}_$ds.jsonl.gz" \
    --out "$E/verify_$NAME.jsonl" --problems $n > "$E/summary_${NAME}_$ds.txt" || exit 1
done
cat "$E"/summary_"${NAME}"_*.txt
