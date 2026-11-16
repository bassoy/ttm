#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# hpc2: do the spinning threads of the flush team slow down the measured call? The drift problems with
# warm teams on cpus 0-31 and 0-63, and on 0-31 with KMP_BLOCKTIME=0, with and without warm teams.
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-tests
P="nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable"
R="bash /ttm/test/experiments/splits/run.sh"
F=/ttm/test/experiments/splits/drift.csv
$P -e RUNTIME=libomp -e PLACE=spread -e WARM=1 -v $T:/ttm:ro tensor:26.04-aocl $R 0-31 cold 10 $F > $D/block-31-warm.csv 2>&1
$P -e RUNTIME=libomp -e PLACE=spread -e WARM=1 -v $T:/ttm:ro tensor:26.04-aocl $R 0-63 cold 10 $F > $D/block-63-warm.csv 2>&1
$P -e RUNTIME=libomp -e PLACE=spread -e WARM=1 -e KMP_BLOCKTIME=0 -v $T:/ttm:ro tensor:26.04-aocl $R 0-31 cold 10 $F > $D/block-31-warm-bt0.csv 2>&1
$P -e RUNTIME=libomp -e PLACE=spread -e KMP_BLOCKTIME=0 -v $T:/ttm:ro tensor:26.04-aocl $R 0-31 cold 10 $F > $D/block-31-bt0.csv 2>&1
echo done > $D/run-block.done
