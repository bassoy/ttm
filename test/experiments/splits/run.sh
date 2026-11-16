#!/bin/bash
# Builds splits.cpp with AOCL and runs it with OMP_PLACES=cores and OMP_PROC_BIND=$BIND, default spread,close.
# Runs inside the tensor image (tensor:26.04-aocl is enough), start it from the ttm checkout:
#   podman run --rm --init --network=none --security-opt label=disable -v $PWD:/ttm:ro tensor:26.04-aocl \
#     bash /ttm/test/experiments/splits/run.sh <cpus> [count|run|cold] [reps] [sdr|grid|problem file] [shape filter] | tee test/experiments/splits/results/<host>/result.csv
# cpus is a taskset list such as 0-15, the run uses one thread per core in it.
# RUNTIME=libomp (podman -e) links LLVM OpenMP instead of GCC's libgomp.
set -e
CPUS=${1:-0-3}
SRC=$(dirname "$0")/splits.cpp
cd /tmp
# RUNTIME=libomp links LLVM OpenMP instead of libgomp; it also serves the GOMP_* calls of AOCL
if [ "${RUNTIME:-libgomp}" = libomp ]; then
  g++ -O3 -std=c++2a -fopenmp -DUSE_BLIS -DNDEBUG -I/ttm/include -I/opt/aocl/include/blis -c $SRC -o splits.o
  g++ splits.o -o splits /opt/aocl/lib/libblis-mt.a -l:libomp.so.5 -lm
else
  g++ -O3 -std=c++2a -fopenmp -DUSE_BLIS -DNDEBUG -I/ttm/include $SRC -I/opt/aocl/include/blis /opt/aocl/lib/libblis-mt.a -lm -o splits
fi
echo "# host=$(hostname) cpus=$CPUS bind=${BIND:-spread,close} runtime=$(ldd ./splits | grep -oE 'lib(gomp|omp)\.so[^ ]*' | head -1) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
OMP_PLACES=cores OMP_PROC_BIND=${BIND:-spread,close} taskset -c $CPUS ./splits ${2:-count} ${3:-7} ${4:-sdr} ${5:-}
