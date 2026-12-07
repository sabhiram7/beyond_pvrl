#!/bin/bash
# Runs on vivi: copies each variant's finished eval samples from the box as soon as they exist.
# Bypasses the shared ssh ControlMaster, which serialises parallel transfers to the box.
#   pull_samples.sh <box_eval_dir> <eval_dir> <dataset> <variant> [<variant> ...]
set -u
B=$1; E=$2; DS=$3; shift 3
SSHN="ssh -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=30"
mkdir -p "$E"
for v in "$@"; do
  f=${v}_$DS.jsonl.gz
  until [ -s "$E/$f" ]; do
    rsync -a -e "$SSHN" "arl-a100:$B/$f" "$E/" 2>/dev/null || sleep 60
  done
  echo "$(date +%T) pulled $f"
done
