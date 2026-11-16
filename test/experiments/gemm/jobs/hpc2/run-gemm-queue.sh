#!/bin/bash
# Record of a run before launch.sh: fixed paths and an uncommitted copy of the checkout, partly in the old layout.
# Where the files it names lie now: test/experiments/README.md, section "Old job scripts".
while [ ! -f /usertemp/ti6/ccs6954/iccs27/run-v23.done ]; do sleep 30; done
cd /usertemp/ti6/ccs6954/iccs27/ttm
for rt in libomp libgomp; do
  nice -n 10 podman --storage-opt vfs.ignore_chown_errors=true run --rm --init --network=none --security-opt label=disable -e RUNTIME=$rt -v /usertemp/ti6/ccs6954/iccs27/ttm:/ttm:ro tensor:26.04-aocl bash /ttm/test/experiments/splits/run-gemm.sh 0-63 cold 5 > /usertemp/ti6/ccs6954/iccs27/gemm-hpc2-32-$rt.csv 2> /usertemp/ti6/ccs6954/iccs27/gemm-hpc2-32-$rt.err
done
echo done > /usertemp/ti6/ccs6954/iccs27/run-gemm.done
