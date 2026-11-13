#!/bin/bash
# Builds variants.cpp for each BLAS as the ttm tests do and runs it on 4 logical CPUs, without and with binding.
# Runs inside the tensor image, start it from the ttm checkout:
#   nice -n 19 podman run --rm --init --network=none --userns=keep-id --security-opt label=disable --cpus=2 --memory=4g \
#     -v $PWD:/ttm:ro tensor:26.04 bash /ttm/test/experiments/variants/run.sh | tee test/experiments/variants/result.txt
# OMP_WAIT_POLICY=passive lets idle OpenMP threads sleep, so the sampler counts only computing threads.
set -e
SRC=$(dirname "$0")/variants.cpp
cd /tmp
CXX="g++ -O2 -std=c++2a -fopenmp -pthread -Wno-deprecated-declarations -I/ttm/include"
$CXX -DUSE_OPENBLAS $SRC -o v_openblas -I/usr/include -L/usr/lib -lopenblas
$CXX -DUSE_BLIS     $SRC -o v_aocl -I/opt/aocl/include/blis /opt/aocl/lib/libblis-mt.a -lm
$CXX -DUSE_MKL      $SRC -o v_mkl -I/usr/include/mkl -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -Wl,--as-needed -lpthread -lm -ldl
for BIN in ${BINS:-v_aocl v_mkl v_openblas}; do
  for bind in "" "OMP_PLACES=cores OMP_PROC_BIND=spread,close"; do
    echo "===== $BIN ${bind:-no binding}"
    env OMP_WAIT_POLICY=passive $bind taskset -c 0-3 ./$BIN
  done
done
