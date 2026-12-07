#!/bin/bash
# The DeepSeek-Prover-V2-7B strategy run on arl-eval: trains common/configs/dsp_strategy.json (resumes after crashes),
# then samples MiniF2F-test, and ProofNet-test unless /data/SKIP_PROOFNET exists, with the final adapter in the scout's
# setting (dsp2 prompt, n=64, T=1, top-p .95, 8192 tokens, seed 0). Lean goes to vivi's pool through the reverse
# forward on 127.0.0.1:50052 plus local REPLs; /data/LOCAL_FRAC sets the local share while it runs.
# Writes /data/samples/dsp/GEN_DONE (or CHAIN_FAILED in the run dir).
#   dsp_strategy.sh [run_dir] [extra trainer args, e.g. --max_steps 3]
set -u
RUN=${1:-/data/runs/dsp_strategy_s0}; shift
cd /data/ARL_dsp
. /data/env.sh
export PYTHONPATH=/data/ARL_dsp ARL_LEAN_SERVER=127.0.0.1:50052 ARL_LEAN_LOCAL_WORKERS=${ARL_LEAN_LOCAL_WORKERS:-8} \
  ARL_LEAN_LOCAL_FRAC=0.2 ARL_LEAN_LOCAL_FRAC_FILE=/data/LOCAL_FRAC VLLM_USE_FLASHINFER_SAMPLER=0
bash common/launch/supervise.sh common/configs/dsp_strategy.json "$RUN" "$@" || { touch "$RUN/CHAIN_FAILED"; exit 1; }
[ -e "$RUN/DONE" ] || exit 0
AD=$(ls -d "$RUN"/adapters/step_* | tail -1)
S=/data/samples/dsp
mkdir -p $S
for ds in minif2f proofnet; do
  [ $ds = proofnet ] && [ -e /data/SKIP_PROOFNET ] && continue
  out=$S/dsp_strategy_$ds.jsonl.gz
  [ -s $out ] && continue
  python -m common.eval_generate --data /data/datasets/ds/$ds.jsonl --split test --fmt E1 --n 64 --seed 0 \
    --model /data/models/DeepSeek-Prover-V2-7B --prompt_format dsp2 --max_tokens 8192 --gpu_memory 0.9 --adapter "$AD" \
    --out $out.tmp.gz > /data/logs/dsp_gen_$ds.log 2>&1 && mv $out.tmp.gz $out || { touch "$RUN/CHAIN_FAILED"; exit 1; }
done
touch $S/GEN_DONE
for i in $(seq 40); do [ -e $S/PULLED ] && break; sleep 30; done
