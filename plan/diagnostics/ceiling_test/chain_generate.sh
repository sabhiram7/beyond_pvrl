#!/bin/bash
# Runs on the box: generates 1024 samples per never-solved MiniF2F problem at the 8x eval settings with
# seed 7, one shard at a time so a crash keeps finished shards. Skips shards already done.
#   chain_generate.sh <shard_dir> <out_dir>
set -u
S=$1; O=$2
source /data/env.sh
cd /data/ARL_Project
mkdir -p "$O"
for f in "$S"/zero*.jsonl; do
  b=$(basename "$f" .jsonl)
  out=$O/base_ceiling_$b.jsonl.gz
  [ -s "$out" ] && continue
  python -m common.eval_generate --data "$f" --split test --fmt E1 --n 1024 --seed 7 \
    --out "$out.tmp.gz" && mv "$out.tmp.gz" "$out" || exit 1
done
touch "$O/GEN_DONE"
