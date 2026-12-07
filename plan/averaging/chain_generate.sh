#!/bin/bash
# Runs on the box: generates the MiniF2F-test (or ProofNet-test) eval samples of each averaged adapter
# with the 8x eval settings (E1, n 64, seed 11, T 1.0, top-p 0.95), one variant after another.
# The LoRA rank comes from each soup's config. Waits for <soup>/READY (touched once its copy is complete).
# Skips outputs already done.
#   chain_generate.sh <soup_dir> <eval_dir> <dataset> <variant> [<variant> ...]
set -u
S=$1; E=$2; DS=$3; shift 3
source /data/env.sh
export PYTHONPATH=/data/averaging/repo
cd /data/averaging/repo
mkdir -p "$E"
for v in "$@"; do
  out=$E/${v}_$DS.jsonl.gz
  [ -s "$out" ] && continue
  while [ ! -e "$S/$v/READY" ]; do sleep 20; done
  rank=$(python -c "import json;print(json.load(open('$S/$v/adapter_config.json'))['r'])")
  echo "$(date +%T) $v rank $rank"
  python -m common.eval_generate --data /data/datasets/ds/$DS.jsonl --split test --fmt E1 --n 64 --seed 11 \
    --adapter "$S/$v" --lora_rank "$rank" --out "$out.tmp.gz" && mv "$out.tmp.gz" "$out" || exit 1
done
echo "$(date +%T) done"
touch "$E/GEN_DONE_$DS"
