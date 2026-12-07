#!/bin/bash
# Writes INDEX.md in the backup folder: static notes (INDEX_notes.md) plus a live table of archives
# with sizes and the commit hash they were built from.
set -eu
DEST=$1; COMMIT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
{
  echo "# ARL backup index"
  echo
  echo "Built $(date -u +%F) from commit \`$COMMIT\` of ~/Files/ARL_Project. Each archive has a .sha256 and a .list.txt (size and path of every file inside)."
  echo
  echo "| archive | size | sha256 (first 12) |"
  echo "|---|---|---|"
  for f in "$DEST"/*.tar.zst; do
    n=$(basename "$f")
    echo "| $n | $(du -h "$f" | cut -f1) | $(cut -c1-12 "$f.sha256") |"
  done
  echo
  cat "$HERE/INDEX_notes.md"
} > "$DEST/INDEX.md"
