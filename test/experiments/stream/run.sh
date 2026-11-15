#!/bin/bash
# Builds stream.cpp with libomp and runs it with OMP_PLACES=cores, the binding comes from proc_bind.
# Runs inside the tensor image, start it from the ttm checkout:
#   podman run --rm --init --network=none --security-opt label=disable -v $PWD:/ttm:ro tensor:26.04-aocl \
#     bash /ttm/test/experiments/stream/run.sh <cpus> [log2 n] [reps] | tee test/experiments/stream/results/<host>/result.csv
set -e
CPUS=${1:-0-3}
cd /tmp
g++ -O3 -march=native -std=c++2a -fopenmp -c $(dirname "$0")/stream.cpp -o stream.o
g++ stream.o -o stream -l:libomp.so.5
echo "# host=$(hostname) cpus=$CPUS $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
OMP_PLACES=cores taskset -c $CPUS ./stream ${2:-26} ${3:-10}
