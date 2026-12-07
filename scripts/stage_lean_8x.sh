#!/bin/bash
# Runs on vivi. Packs the built Lean toolchain, Mathlib fork and LeanInteract REPL cache into ~16
# size-balanced zstd tar shards (plus the directory list: parallel untars race on mkdir), so a fresh box gets them in a few minutes over parallel streams.
#   stage_lean_8x.sh [src=/data3/venkatavks/arl_tmp] [dst=/data3/venkatavks/arl_stage]
set -eu
SRC=${1:-/data3/venkatavks/arl_tmp}
DST=${2:-/data3/venkatavks/arl_stage}
SHARDS=${SHARDS:-16}
mkdir -p "$DST/lean"
cd "$SRC"
find elan mathlib4 lean_cache -type f -printf '%s\t%p\n' | sort -rn > "$DST/lean/files.tsv"
awk -F'\t' -v n="$SHARDS" -v d="$DST/lean" '
  BEGIN { for (i = 0; i < n; i++) s[i] = 0 }
  { m = 0; for (i = 1; i < n; i++) if (s[i] < s[m]) m = i; s[m] += $1; print $2 > sprintf("%s/list_%02d", d, m) }' "$DST/lean/files.tsv"
find elan mathlib4 lean_cache -type l > "$DST/lean/list_links"
find elan mathlib4 lean_cache -type d > "$DST/lean/dirs.txt"
find "$DST/lean" -name 'list_*' ! -name '*.zst' | xargs -P "$SHARDS" -I{} sh -c 'tar -cf - --files-from={} | zstd -q -3 -T2 -o {}.tar.zst -f'
find elan mathlib4 lean_cache -type f -print0 | xargs -0 -P 32 -n 500 sha256sum | sort -k2 > "$DST/lean/files.sha256"
du -sh "$SRC/elan" "$SRC/mathlib4" "$SRC/lean_cache" "$DST"/lean/*.tar.zst | tail -n +1
