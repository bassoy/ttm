#!/bin/bash
# Builds gemm.cpp with AOCL and measures the cold gemm surface with OMP_PLACES=cores and OMP_PROC_BIND=close.
# Runs inside the tensor image, start it from the ttm checkout:
#   podman run --rm --init --network=none --security-opt label=disable -v $PWD:/ttm:ro tensor:26.04-aocl \
#     bash /ttm/test/experiments/gemm/run.sh <cpus> [count|cold|throughput] [reps] | tee test/experiments/gemm/results/<host>/gemm.csv
# RUNTIME=libomp (podman -e) links LLVM OpenMP instead of GCC's libgomp.
set -e
CPUS=${1:-0-3}
SRC=$(dirname "$0")/gemm.cpp
cd /tmp
if [ "${RUNTIME:-libgomp}" = libomp ]; then
  g++ -O3 -std=c++2a -fopenmp -DUSE_BLIS -DNDEBUG -I/ttm/include -I/opt/aocl/include/blis -c $SRC -o gemm.o
  g++ gemm.o -o gemm /opt/aocl/lib/libblis-mt.a -l:libomp.so.5 -lm
else
  g++ -O3 -std=c++2a -fopenmp -DUSE_BLIS -DNDEBUG -I/ttm/include $SRC -I/opt/aocl/include/blis /opt/aocl/lib/libblis-mt.a -lm -o gemm
fi
echo "# host=$(hostname) cpus=$CPUS runtime=$(ldd ./gemm | grep -oE 'lib(gomp|omp)\.so[^ ]*' | head -1) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
OMP_PLACES=cores OMP_PROC_BIND=close taskset -c $CPUS ./gemm ${2:-count} ${3:-5}
