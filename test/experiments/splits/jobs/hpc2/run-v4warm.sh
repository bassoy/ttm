#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# hpc2: the team-cost probe on all 32 cores, then all of v4 (v4a and v4b) on all 32 cores, cold with warm teams
# (WARM=1), tensors touched by all cores, both placements.
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-v4warm
P='nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable'
$P -v $T:/ttm:ro tensor:26.04-aocl bash /ttm/test/experiments/teams/run.sh 0-31 > $D/teams-hpc2-32.csv 2> $D/teams-hpc2-32.err
$P -e RUNTIME=libomp -e WARM=1 -v $T:/ttm:ro tensor:26.04-aocl \
  bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 /ttm/test/experiments/splits/v4.csv > $D/splits-hpc2-32-v4-warm.csv 2> $D/splits-v4-warm.err
echo done > $D/run-v4warm.done
