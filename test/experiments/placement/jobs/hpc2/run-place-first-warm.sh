#!/bin/bash
# Record of a run before launch.sh: fixed paths, sources from commit c3078d3 in the new layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# hpc2: v4a on cpus 0-31 (one thread per core) with the tensors filled by the main thread (DATA=first),
# cold with warm teams (WARM=1), both placements. The partner with the tensors filled by all cores is v4warm.
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-first-warm
nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable \
  -e RUNTIME=libomp -e WARM=1 -e DATA=first -v $T:/ttm:ro -v $D:/data:ro tensor:26.04-aocl \
  bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 /data/v4a.csv > $D/splits-hpc2-32-v4a-first-warm.csv 2> $D/splits-v4a-first-warm.err
echo done > $D/run-place-first-warm.done
