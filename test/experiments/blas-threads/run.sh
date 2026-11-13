#!/bin/bash
# Runs the BLAS thread experiments on 4 logical CPUs:
#   places.cpp  places and binding of libgomp and LLVM libomp without OMP_PLACES
#   get.cpp     what bli_thread_get_num_threads returns inside a region (AOCL)
#   get2.cpp    the same through the helpers of ttm.h
#   leak.cpp    whether the BLAS threads of a loop thread leak into later regions
# Runs inside the tensor image, start it from the ttm checkout:
#   nice -n 19 podman run --rm --init --network=none --userns=keep-id --security-opt label=disable --cpus=2 --memory=4g \
#     -v $PWD:/ttm:ro tensor:26.04 bash /ttm/test/experiments/blas-threads/run.sh | tee test/experiments/blas-threads/result.txt
# The experiments vary OMP_MAX_ACTIVE_LEVELS on purpose, it is the quantity under test.
set -e
DIR=$(dirname "$0")
cd /tmp
AOCL="-I/opt/aocl/include/blis /opt/aocl/lib/libblis-mt.a -lm"
CXX="g++ -O2 -std=c++2a -fopenmp -pthread -Wno-deprecated-declarations -I/ttm/include"

echo "===== places: libgomp"
g++ -fopenmp $DIR/places.cpp -o p_gomp && taskset -c 0-3 ./p_gomp
echo "===== places: LLVM libomp"
g++ -fopenmp -c $DIR/places.cpp -o p.o && g++ p.o -o p_omp -l:libomp.so.5 && taskset -c 0-3 ./p_omp

g++ -O2 -fopenmp $DIR/get.cpp $AOCL -o g
$CXX -DUSE_BLIS $DIR/get2.cpp $AOCL -o g2
for levels in 1 2; do
  echo "===== get, get2: OMP_MAX_ACTIVE_LEVELS=$levels"
  OMP_MAX_ACTIVE_LEVELS=$levels taskset -c 0-3 ./g
  OMP_MAX_ACTIVE_LEVELS=$levels taskset -c 0-3 ./g2
done

$CXX -DUSE_OPENBLAS $DIR/leak.cpp -o l_openblas -I/usr/include -L/usr/lib -lopenblas
$CXX -DUSE_BLIS     $DIR/leak.cpp -o l_aocl $AOCL
$CXX -DUSE_MKL      $DIR/leak.cpp -o l_mkl -I/usr/include/mkl -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -Wl,--as-needed -lpthread -lm -ldl
for BIN in l_openblas l_aocl l_mkl; do
  for levels in 1 2; do
    echo "===== leak: $BIN OMP_MAX_ACTIVE_LEVELS=$levels"
    OMP_WAIT_POLICY=passive OMP_MAX_ACTIVE_LEVELS=$levels taskset -c 0-3 ./$BIN
  done
done
