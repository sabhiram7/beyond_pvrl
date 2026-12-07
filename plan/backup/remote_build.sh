#!/bin/bash
# Runs on vivi (piped through ssh by make_backup.sh). Builds the per-category zstd archives under
# $1 (default /data3/venkatavks/arl_backup) and only rebuilds an archive when its file list,
# sizes or mtimes changed since the last build.
set -u
B=${1:-/data3/venkatavks/arl_backup}
R=/data3/venkatavks
mkdir -p "$B/lists" "$B/state" "$B/stage/strategy_gen"
cd $R
BR=${B#$R/}

EXCL_DIRS='-not -path */ARL_Project/* -not -path */repo/* -not -path */.venv/* -not -path */.git/* -not -path */mathlib* -not -path */.lake/* -not -path */__pycache__/*'
NOWEIGHTS='-not -name *.safetensors -not -name *.pt -not -name *.pth -not -name *.bin -not -name *.olean -not -name *.ilean'

newest_step() {
  ls -d "$1"/adapters/step_* "$1"/ckpt/step_* 2>/dev/null | awk -F/step_ '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2-
}
step_files() { find "$1" -type f -not -name 'optim*' -not -name '*.pt' -not -name '*.pth' -print0; }

lists_adapters_8x() {
  for r in arl_outputs/8x/runs/*/; do d=$(newest_step "${r%/}"); [ -n "$d" ] && step_files "$d"; done
}
lists_adapters_hard() {
  for r in arl_outputs/hard/*/runs/*/ arl_outputs/hard_unl/runs/*/; do
    r=${r%/}
    for d in "$r"/adapters/step_*; do [ -d "$d" ] && step_files "$d"; done
    d=$(newest_step "$r"); [ -n "$d" ] && step_files "$d"
  done
}
lists_adapters_strategy() {
  for d in "$BR"/stage/strategy_gen/step_*; do [ -d "$d" ] && step_files "$d"; done
  for d in arl_outputs/strategy/runs/*/adapters/step_*; do [ -d "$d" ] && step_files "$d"; done
  for r in arl_outputs/strategy/runs/*/; do d=$(newest_step "${r%/}"); [ -n "$d" ] && step_files "$d"; done
}
lists_adapters_ttrl() {
  for d in arl_outputs/ttrl*/adapters/*/ arl_outputs/*unl*/adapters/*/; do [ -d "$d" ] && step_files "${d%/}"; done
}
lists_runlogs() {
  find arl_outputs -type f \( -path '*/runs/*' -o -path '*/logs/*' \) -not -path '*/adapters/*' -not -path '*/ckpt/*' \
    $NOWEIGHTS -size -200M -print0
}
lists_results() {
  find arl_outputs -type f -not -path '*/runs/*' -not -path '*/logs/*' $NOWEIGHTS -size -200M -print0
  find arl_outputs/strategy/step_* -type f $NOWEIGHTS -print0 2>/dev/null
  for d in ceiling_test opener_test model_scout repair repro_gap closer_rescue failure_audit why_flat gate guided strat strat_p2 strat_patches plan_logs plan_probe averaging eval_rehearsal fix_proofnet_ids dsp_prep logs; do
    find arl_tmp/$d -type f $EXCL_DIRS $NOWEIGHTS -size -200M \
      \( -name '*.jsonl.gz' -o -name '*.jsonl' -o -name '*.json' -o -name '*.md' -o -name '*.log' -o -name '*.sh' -o -name '*.py' -o -name '*.txt' -o -name '*.csv' \) -print0 2>/dev/null
  done
  find arl_tmp -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' -o -name '*.md5' \) -print0
  [ -d "$BR/stage/research" ] && find "$BR/stage/research" -type f -print0
}
lists_datasets() {
  find arl_stage/datasets -type f -not -path '*mathlib*' -not -path '*/.lake/*' -not -name '*.olean' -print0
}

build() {
  name=$1
  lists_$name | sort -z -u > "$B/lists/$name.0"
  fp=$(tr '\0' '\n' < "$B/lists/$name.0" | xargs -d '\n' -r stat -c '%n %s %Y' | sha256sum | cut -d' ' -f1)
  if [ -f "$B/$name.tar.zst" ] && [ "$(cat "$B/state/$name.fp" 2>/dev/null)" = "$fp" ]; then
    echo "skip $name (unchanged)"; return
  fi
  echo "build $name ($(tr -cd '\0' < "$B/lists/$name.0" | wc -c) files)"
  tar --null -T "$B/lists/$name.0" --warning=no-file-changed -cf - | zstd -T0 -3 -q -f -o "$B/$name.tar.zst.tmp"
  mv "$B/$name.tar.zst.tmp" "$B/$name.tar.zst"
  tr '\0' '\n' < "$B/lists/$name.0" | xargs -d '\n' -r stat -c '%s %n' > "$B/$name.list.txt"
  (cd "$B" && sha256sum "$name.tar.zst" > "$name.tar.zst.sha256")
  echo "$fp" > "$B/state/$name.fp"
}

# arl-gen's strategy_s0 adapters were checked identical (size, config md5) to the vivi copies; the link to
# arl-gen is ~1 MB/s, so only fetch it when FETCH_GEN=1.
if [ "${FETCH_GEN:-0}" = 1 ]; then
  rsync -a --partial -e 'ssh -o ControlPath=none' --include='*/' --include='adapter_model.safetensors' --include='adapter_config.json' --include='README.md' --exclude='*' \
    arl-gen:/data/runs/strategy_s0/adapters/ "$B/stage/strategy_gen/"
fi

for n in datasets results runlogs adapters_8x adapters_hard adapters_strategy adapters_ttrl; do build $n; done
ls -l "$B"/*.tar.zst
