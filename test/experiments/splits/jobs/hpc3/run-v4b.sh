#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
cd /usertemp/ti6/ccs6954/iccs27/ttm-v4
nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable -e RUNTIME=libomp -v /usertemp/ti6/ccs6954/iccs27/ttm-v4:/ttm:ro tensor:26.04-aocl bash /ttm/test/experiments/splits/run.sh 0-63 cold 5 /ttm/test/experiments/splits/v4b.csv > /usertemp/ti6/ccs6954/iccs27/splits-$(hostname)-32-v4b-cold.csv 2> /usertemp/ti6/ccs6954/iccs27/splits-v4b-cold.err
echo done > /usertemp/ti6/ccs6954/iccs27/run-v4b.done
