#!/bin/bash
# Record of a run before launch.sh: fixed paths, sources from commit eea18ac in the new layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
# hpc2, after the DATA=first rerun: why are 1 x T and other splits with few BLAS threads slower with
# cpus 0-31 than with 0-63? Three probes, all with libomp:
# the team probe with the new column after flush with warm-up, the cold gemm surface on 0-31 and again
# on 0-63 (BLAS alone, no ttm teams), and the drift problems with warm teams on 0-31, once as before and
# twice with hot nested teams (KMP_HOT_TEAMS_MAX_LEVEL=2, then also KMP_HOT_TEAMS_MODE=1).
D=/usertemp/ti6/ccs6954/iccs27; T=$D/ttm-slow; O=$D/slow
P="nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable -e RUNTIME=libomp -v $T:/ttm:ro"
I=tensor:26.04-aocl
F=/ttm/test/experiments/repro/drift.csv
mkdir -p $O
while [ ! -f $D/run-place-first-warm.done ]; do sleep 60; done
log() { echo "$(date +%T) $*" >> $O/steps.log; }
log start
$P $I bash /ttm/test/experiments/teams/run.sh 0-31 > $O/teams-0-31.csv 2> $O/teams-0-31.err; log teams
for c in 0-31 0-63; do
  $P $I bash /ttm/test/experiments/gemm/run.sh $c cold 5 > $O/gemm-$c.csv 2> $O/gemm-$c.err; log gemm $c
done
$P -e PLACE=spread -e WARM=1 $I bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 $F > $O/drift-31-warm.csv 2> $O/drift-31-warm.err; log drift
$P -e PLACE=spread -e WARM=1 -e KMP_HOT_TEAMS_MAX_LEVEL=2 $I bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 $F > $O/drift-31-warm-hot2.csv 2> $O/drift-31-warm-hot2.err; log drift hot2
$P -e PLACE=spread -e WARM=1 -e KMP_HOT_TEAMS_MAX_LEVEL=2 -e KMP_HOT_TEAMS_MODE=1 $I bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 $F > $O/drift-31-warm-hot2-mode1.csv 2> $O/drift-31-warm-hot2-mode1.err; log drift hot2 mode1
echo done > $D/run-slow-1xT.done
