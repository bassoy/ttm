#!/bin/bash
# Builds overhead.cpp once with GCC's libgomp and once with LLVM libomp and runs it on 4 logical CPUs.
# Runs inside the tensor image, start it from the ttm checkout:
#   nice -n 19 podman run --rm --init --network=none --userns=keep-id --security-opt label=disable --cpus=2 --memory=4g \
#     -v $PWD:/ttm:ro tensor:26.04 bash /ttm/test/experiments/nested-overhead/run.sh | tee test/experiments/nested-overhead/result.txt
set -e
SRC=$(dirname "$0")/overhead.cpp
cd /tmp
g++ -O2 -fopenmp $SRC -o o_gomp
g++ -O2 -fopenmp -c $SRC -o o.o && g++ o.o -o o_omp -l:libomp.so.5
for BIN in o_gomp o_omp; do
  echo "===== $BIN ($(ldd ./$BIN | grep -oE 'lib(gomp|omp)\.so[^ ]*' | head -1))"
  for run in 1 2 3; do taskset -c 0-3 ./$BIN 2000; done
done
