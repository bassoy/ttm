#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# Flush comparison on one socket of hpc2: waits for the v4a run of this socket, then three interleaved
# rounds of the four FLUSH variants on the 60 problems of result-yoga-4-flush/sub.csv.
s=$1; cpus=$2
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-flush; O=$D/flush
mkdir -p $O
while [ ! -f $D/run-v4a-s$s.done ]; do sleep 30; done
for r in 1 2 3; do for f in write read evict both; do
  start=$(date +%s)
  nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable \
    -e RUNTIME=libomp -e FLUSH=$f -v $T:/ttm:ro tensor:26.04-aocl \
    bash /ttm/test/experiments/splits/run.sh $cpus cold 10 /ttm/test/experiments/splits/result-yoga-4-flush/sub.csv \
    > $O/hpc2-s$s-16-$f-r$r.csv 2> $O/hpc2-s$s-16-$f-r$r.err
  echo "$(date +%T) socket $s round $r $f: $(( $(date +%s) - start )) s, load $(cut -d' ' -f1 /proc/loadavg)" >> $O/times.log
done; done
echo done > $O/flush-s$s.done
