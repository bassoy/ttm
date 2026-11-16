#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# NUMA probe on hpc2: memory-bound cases 6/7 with m = n1 and a compute-bound control, 32 and 16 threads,
# spread and compact, tensors on node 0 (DATA=first) or on both nodes (DATA=spread), warm teams.
# numastat logs where the pages of the running splits process lie.
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-numa
for data in first spread; do
  nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable \
    -e RUNTIME=libomp -e WARM=1 -e TMIN=16 -e DATA=$data -v $T:/ttm:ro tensor:26.04-aocl \
    bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 /ttm/test/experiments/splits/numa-probe.csv \
    > $D/numa-$data.csv 2> $D/numa-$data.err &
  pid=$!
  : > $D/numa-$data.numastat
  while kill -0 $pid 2>/dev/null; do
    sp=$(pgrep -n -x splits)
    [ -n "$sp" ] && { echo "$(date +%T) $(grep -m1 -v '^#' $D/numa-$data.csv | head -0; tail -n 1 $D/numa-$data.csv | cut -d, -f1,11,12,14)"; numastat -p $sp | grep -E 'Total'; } >> $D/numa-$data.numastat
    sleep 15
  done
done
echo done > $D/run-numa.done
