#!/bin/bash
# Generates and verifies the pass@k eval of one model on MiniF2F-test and ProofNet-test (same seed and
# settings for every model), then writes <eval>/<name>.EVAL_DONE. Verification uses the shared Lean pool.
# EVAL_GEN_ONLY=1 stops after generation, for a pool that must not take ProofNet's many headers.
# EVAL_MODEL, EVAL_PROMPT_FORMAT and EVAL_MAX_TOKENS switch the base (DeepSeek-Prover-V2: dsp2, 8192); unset = STP.
#   eval_model.sh <name> <gpu> [adapter_dir]
set -u
NAME=$1; GPU=$2; AD=${3:-}
E=${EVAL_DIR:-/data/outputs/eval}
D=/data/datasets/ds
N=${EVAL_N:-64}
SEED=${EVAL_SEED:-11}
FMT=${EVAL_FMT:-$(cat /data/EVAL_FMT 2>/dev/null || echo E1)}
mkdir -p "$E"
for ds in minif2f proofnet; do
  out=$E/${NAME}_$ds.jsonl.gz
  [ -s "$out" ] && continue
  CUDA_VISIBLE_DEVICES=$GPU python -m common.eval_generate --data $D/$ds.jsonl --split test --fmt "$FMT" --n "$N" \
    --seed "$SEED" ${AD:+--adapter "$AD"} ${EVAL_MODEL:+--model "$EVAL_MODEL"} \
    ${EVAL_PROMPT_FORMAT:+--prompt_format "$EVAL_PROMPT_FORMAT"} ${EVAL_MAX_TOKENS:+--max_tokens "$EVAL_MAX_TOKENS"} --out "$out.tmp.gz" && mv "$out.tmp.gz" "$out" || exit 1
done
if [ "${EVAL_GEN_ONLY:-0}" = 1 ]; then touch "$E/$NAME.GEN_DONE"; exit 0; fi
for ds in minif2f proofnet; do
  n=244; [ $ds = proofnet ] && n=186
  python -m common.eval_verify --timeout "${EVAL_TIMEOUT:-60}" --samples "$E/${NAME}_$ds.jsonl.gz" \
    --out "$E/verify_$NAME.jsonl" --problems $n > "$E/summary_${NAME}_$ds.txt" || exit 1
done
touch "$E/$NAME.EVAL_DONE"
