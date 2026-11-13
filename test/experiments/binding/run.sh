#!/bin/bash
# Builds binding.cpp for each BLAS as the ttm tests do and runs it on 4 logical CPUs.
# Runs inside the tensor image, start it from the ttm checkout:
#   nice -n 19 podman run --rm --init --network=none --userns=keep-id --security-opt label=disable --cpus=2 --memory=4g \
#     -v $PWD:/ttm:ro tensor:26.04 bash /ttm/test/experiments/binding/run.sh | tee test/experiments/binding/result.txt
# BINS, MODES and SPLITS (podman -e) restrict the runs, for example -e BINS=b_mkl -e MODES=threads -e SPLITS=2x2.
set -e
SRC=$(dirname "$0")/binding.cpp
cd /tmp
CXX="g++ -O2 -std=c++2a -fopenmp -pthread -Wno-deprecated-declarations -I/ttm/include"
$CXX -DUSE_OPENBLAS $SRC -o b_openblas -I/usr/include -L/usr/lib -lopenblas -ldl
$CXX -DUSE_BLIS     $SRC -o b_aocl -I/opt/aocl/include/blis /opt/aocl/lib/libblis-mt.a -lm -ldl
$CXX -DUSE_MKL      $SRC -o b_mkl -I/usr/include/mkl -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -Wl,--as-needed -lpthread -lm -ldl
for BIN in ${BINS:-b_aocl b_mkl b_openblas}; do
  for mode in ${MODES:-none threads cores}; do
    for split in ${SPLITS:-4x1 2x2 1x4}; do
      echo "===== $BIN $mode $split"
      taskset -c 0-3 ./$BIN $mode ${split%x*} ${split#*x}
    done
  done
done
