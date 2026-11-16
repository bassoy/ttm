#!/bin/bash
# Builds calls.cpp with AOCL and libomp and runs it with OMP_PLACES=cores.
# OMP_PROC_BIND defaults to spread,close as in splits/run.sh; set BIND and KMP_BLOCKTIME with podman -e to vary them.
# Runs inside the tensor image, start it from the ttm checkout:
#   podman run --rm --init --network=none --security-opt label=disable -v $PWD:/ttm:ro tensor:26.04-aocl \
#     bash /ttm/test/experiments/calls/run.sh <cpus> [calls] [reps] | tee test/experiments/calls/results/<host>/result.csv
set -e
CPUS=${1:-0-3}
cd /tmp
g++ -O3 -std=c++2a -fopenmp -DUSE_BLIS -DNDEBUG -I/ttm/include -I/opt/aocl/include/blis -c $(dirname "$0")/calls.cpp -o calls.o
g++ calls.o -o calls /opt/aocl/lib/libblis-mt.a -l:libomp.so.5 -lm
echo "# host=$(hostname) cpus=$CPUS runtime=$(ldd ./calls | grep -oE 'libomp\.so[^ ]*' | head -1) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
OMP_PLACES=cores OMP_PROC_BIND=${BIND:-spread,close} taskset -c $CPUS ./calls ${2:-1000} ${3:-7}
