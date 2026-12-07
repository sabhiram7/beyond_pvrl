#!/bin/bash
# Runs on vivi: copies finished sample shards from the box as they appear (the box stops itself when
# generation ends, so this must keep up), checking md5 against the box copy. Exits when all 4 are here.
D=/data3/venkatavks/arl_tmp/ceiling_test/samples
mkdir -p $D
while [ $(ls $D/*.jsonl.gz 2>/dev/null | wc -l) -lt 4 ]; do
  for f in $(ssh -o ConnectTimeout=20 arl-a100 'ls /data/ceiling/out/*.jsonl.gz' 2>/dev/null | grep -v tmp); do
    b=$(basename $f)
    [ -s $D/$b ] && continue
    scp -q arl-a100:$f $D/$b.part || continue
    r=$(ssh arl-a100 "md5sum $f" | cut -d' ' -f1)
    l=$(md5sum $D/$b.part | cut -d' ' -f1)
    [ "$r" = "$l" ] && gzip -t $D/$b.part && mv $D/$b.part $D/$b && echo "$(date +%T) pulled $b"
  done
  sleep 45
done
echo "$(date +%T) all pulled"
