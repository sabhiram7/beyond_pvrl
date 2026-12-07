#!/bin/bash
# First command on a fresh box: points /data at the largest local filesystem and makes it ours.
#   ssh arl-8x 'bash -s' < common/launch/box_init_8x.sh
set -eu
if [ -d /data ] && [ -w /data ]; then mkdir -p /data/logs; echo "/data exists: $(df -h /data | awk 'NR==2 {print $2, $4}')"; exit 0; fi
M=$(df -P -x tmpfs -x devtmpfs -x overlay -x squashfs | awk 'NR>1 {print $4, $6}' | sort -n | tail -1 | cut -d' ' -f2)
if [ "$M" = / ]; then sudo mkdir -p /data; else sudo mkdir -p "$M/arl" && sudo ln -sfn "$M/arl" /data; fi
sudo chown "$(id -u):$(id -g)" /data/
mkdir -p /data/logs
echo "/data -> $(readlink -f /data): $(df -h /data/ | awk 'NR==2 {print $2 " total, " $4 " free"}')"
