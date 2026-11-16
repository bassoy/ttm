#!/bin/bash
# hpc2: does OMP_PROC_BIND=close remove the extra cost per call of 1 x T (../../../calls/README.md)
# without changing the other splits? Runs the drift problems with cpus 0-31, warm teams and spread placement,
# first with spread,close as all splits runs so far, then with close. The loop teams bind spread by their clause.
# Start it from the ttm checkout with test/experiments/launch.sh hpc2 repro/jobs/hpc2/run-bind.sh.
# Output in $O: drift-31-warm-<bind>.csv, steps.log, monitor.log and done at the end.
T=${T:?set by launch.sh}; O=${O:?set by launch.sh}
P="nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable -v $T:/ttm:ro -e RUNTIME=libomp"
I=tensor:26.04-aocl
F=/ttm/test/experiments/repro/drift.csv
. $T/test/experiments/monitor.sh
monitor &
log "start $(cat $T/COMMIT)"
for b in spread,close close; do
  name=drift-31-warm-${b%%,*}
  $P -e BIND=$b -e PLACE=spread -e WARM=1 $I bash /ttm/test/experiments/splits/run.sh 0-31 cold 10 $F > $O/$name.csv 2> $O/$name.err
  log "$name rc=$?"
done
echo done > $O/done
wait
