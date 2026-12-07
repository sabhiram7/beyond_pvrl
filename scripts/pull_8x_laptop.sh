#!/bin/bash
# Runs on the laptop. Copies the 8x window's artifacts from vivi (pulled there by scripts/watch_8x.sh)
# into outputs/8x and checks them against the box's manifest.
#   scripts/pull_8x_laptop.sh [src=vivi:/data3/venkatavks/arl_outputs/8x] [dst=outputs/8x]
set -eu
SRC=${1:-vivi:/data3/venkatavks/arl_outputs/8x}
DST=${2:-$(dirname "$0")/../outputs/8x}
mkdir -p "$DST"
rsync -a --partial "$SRC/" "$DST/"
cd "$DST" && sha256sum -c --quiet MANIFEST.sha256 && echo "verified $(wc -l < MANIFEST.sha256) files, $(du -sh . | cut -f1) in $(pwd)"
