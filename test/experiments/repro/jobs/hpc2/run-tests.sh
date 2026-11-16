#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# hpc2, after v4warm: STREAM on 32 cores, the gemm throughput of 32 single-threaded gemm,
# then the drift test, the drifted problems of v4a cold without warm teams on cpus 0-31 and 0-63, twice each.
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-tests
P="nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable"
while [ ! -f $D/run-v4warm.done ]; do sleep 60; done
echo "$(date +%T) start" > $D/run-tests.log
$P -v $T:/ttm:ro tensor:26.04-aocl bash /ttm/test/experiments/stream/run.sh 0-31 27 10 > $D/stream-hpc2-32.csv 2> $D/stream-hpc2-32.err
echo "$(date +%T) stream" >> $D/run-tests.log
$P -e RUNTIME=libomp -v $T:/ttm:ro tensor:26.04-aocl bash /ttm/test/experiments/splits/run-gemm.sh 0-31 throughput 5 > $D/gemm-hpc2-32-throughput.csv 2> $D/gemm-throughput.err
echo "$(date +%T) gemm" >> $D/run-tests.log
for i in 1 2; do for c in 0-31 0-63; do
  $P -e RUNTIME=libomp -e PLACE=spread -v $T:/ttm:ro tensor:26.04-aocl \
    bash /ttm/test/experiments/splits/run.sh $c cold 10 /ttm/test/experiments/splits/drift.csv > $D/drift-hpc2-$c-$i.csv 2> $D/drift-$c-$i.err
  echo "$(date +%T) drift $c $i" >> $D/run-tests.log
done; done
echo done > $D/run-tests.done
