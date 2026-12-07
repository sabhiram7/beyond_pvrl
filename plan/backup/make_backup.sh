#!/bin/bash
# Rebuilds the project backup. Code is packed on the laptop (git bundle + uncommitted files), everything
# else is built on vivi by remote_build.sh, then only changed archives are copied to ~/Files/ARL_backup
# and verified with sha256sum -c. Safe to rerun after each new result.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HERE=$REPO/plan/backup
DEST=${DEST:-$HOME/Files/ARL_backup}
VB=/data3/venkatavks/arl_backup
mkdir -p "$DEST"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

cd "$REPO"
git bundle create "$T/repo.bundle" --all >/dev/null 2>&1
git diff HEAD > "$T/uncommitted_tracked.patch"
git rev-parse HEAD > "$T/COMMIT"
git ls-files --others --exclude-standard -z | grep -zv '^outputs/' > "$T/untracked.0" || true
tar --null -T "$T/untracked.0" -cf "$T/untracked.tar" 2>/dev/null || true
tar --sort=name --mtime=@0 --owner=0 --group=0 -C "$T" -cf - repo.bundle uncommitted_tracked.patch COMMIT untracked.tar \
  | zstd -T0 -3 -q -o "$T/code.tar.zst"
(cd "$T" && sha256sum code.tar.zst > code.tar.zst.sha256)
(cd "$T" && tar --zstd -tvf code.tar.zst > code.list.txt)

ssh vivi "mkdir -p $VB/stage/research"
rsync -a --delete research/ vivi:$VB/stage/research/
rsync -a --partial --checksum "$T/code.tar.zst" "$T/code.tar.zst.sha256" "$T/code.list.txt" vivi:$VB/
ssh vivi "bash -s -- $VB" < "$HERE/remote_build.sh"

rsync -a --partial --progress --include='*.tar.zst' --include='*.sha256' --include='*.list.txt' --exclude='*' \
  vivi:$VB/ "$DEST/"
cd "$DEST"
sha256sum -c ./*.sha256
bash "$HERE/make_index.sh" "$DEST" "$(cat "$T/COMMIT")"
du -sh "$DEST"
