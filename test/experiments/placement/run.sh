#!/bin/bash
# Builds placement.cpp with AOCL and libomp and runs it with OMP_PLACES=cores and OMP_PROC_BIND=spread,close.
# Runs inside the tensor image (tensor:26.04-aocl is enough), start it from the ttm checkout:
#   podman run --rm --init --network=none --security-opt label=disable -v $PWD:/ttm:ro tensor:26.04-aocl \
#     bash /ttm/test/experiments/placement/run.sh <cpus> | tee test/experiments/placement/results/<host>/result.txt
# cpus is a taskset list such as 0-15, the run uses one thread per core in it.
set -e
CPUS=${1:-0-7}
cd /tmp
g++ -O3 -std=c++2a -fopenmp -DUSE_BLIS -DNDEBUG -I/ttm/include -I/opt/aocl/include/blis -c $(dirname "$0")/placement.cpp -o placement.o
g++ placement.o -o placement /opt/aocl/lib/libblis-mt.a -l:libomp.so.5 -lm
echo "# host=$(hostname) cpus=$CPUS $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
OMP_PLACES=cores OMP_PROC_BIND=spread,close taskset -c $CPUS ./placement
