#!/bin/bash
# Ladder (a) on the 1x box: format pilot (MiniF2F-test x {E1, E1nonl, E2} x n=8) and main generation
# (E1, n=32, MiniF2F + ProofNet test), then offline verification. The (a0) statement check runs alongside.
set -e
source /data/env.sh
cd /data/ARL_Project
O=/data/outputs/ladder_a
D=/data/datasets/ds
mkdir -p $O
export ARL_LEAN_WORKERS=${ARL_LEAN_WORKERS:-10}
python -m common.ladder_a0 statements > $O/statements.json 2> $O/statements.err &
ST=$!
for fmt in E1 E1nonl E2; do
  [ -s $O/pilot_$fmt.jsonl.gz ] || python -m common.eval_generate --data $D/minif2f.jsonl --split test --fmt $fmt --n 8 --seed 0 --out $O/pilot_$fmt.jsonl.gz
done
[ -s $O/main_minif2f_E1.jsonl.gz ] || python -m common.eval_generate --data $D/minif2f.jsonl --split test --fmt E1 --n 32 --seed 1 --out $O/main_minif2f_E1.jsonl.gz
[ -s $O/main_proofnet_E1.jsonl.gz ] || python -m common.eval_generate --data $D/proofnet.jsonl --split test --fmt E1 --n 32 --seed 1 --out $O/main_proofnet_E1.jsonl.gz
wait $ST || true
python -m common.eval_verify --samples $O/pilot_E1.jsonl.gz $O/pilot_E1nonl.jsonl.gz $O/pilot_E2.jsonl.gz --out $O/pilot_results.jsonl.gz --problems 244 > $O/pilot_summary.txt
python -m common.eval_verify --samples $O/main_minif2f_E1.jsonl.gz --out $O/main_results.jsonl.gz --problems 244 > $O/main_minif2f_summary.txt
python -m common.eval_verify --samples $O/main_proofnet_E1.jsonl.gz --out $O/main_results.jsonl.gz --problems 186 > $O/main_proofnet_summary.txt
echo DONE > $O/DONE
