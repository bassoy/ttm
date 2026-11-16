#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
while [ ! -f /usertemp/ti6/ccs6954/iccs27/run-all.done ]; do sleep 30; done
cd /usertemp/ti6/ccs6954/iccs27/ttm
for set in grid sdr; do
  nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable -e RUNTIME=libomp -v /usertemp/ti6/ccs6954/iccs27/ttm:/ttm:ro tensor:26.04-aocl bash /ttm/test/experiments/splits/run.sh 0-63 cold 7 $set > /usertemp/ti6/ccs6954/iccs27/splits-hpc2-32-$set-cold.csv 2> /usertemp/ti6/ccs6954/iccs27/splits-hpc2-32-$set-cold.err
done
echo done > /usertemp/ti6/ccs6954/iccs27/run-cold.done
