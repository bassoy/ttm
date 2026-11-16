#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# v4a on all 32 cores of hpc2, every split below 32 threads spread and compact, cold, at least 10 calls.
D=/usertemp/ti6/ccs6954/iccs27
cd $D/ttm-place
nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable \
  -e RUNTIME=libomp -v $D/ttm-place:/ttm:ro -v $D:/data:ro tensor:26.04-aocl \
  bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 /data/v4a.csv > $D/splits-hpc2-32-v4a-place.csv 2> $D/splits-v4a-place.err
echo done > $D/run-place.done
