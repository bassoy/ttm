#!/bin/bash
# Builds and runs the gtest suite of ttm or ttv inside the tensor image with few resources.
# Usage: tlib-test.sh ttm|ttv OPENBLAS|BLIS|MKL [gtest filter]
# Default filter: only the tests of the thread split. Pass '*' for the full suite.
# CPUS (default 0-3, two physical cores on this laptop) and MEM (default 4g) limit the container,
# IMAGE (default tensor:26.04) picks the image, e.g. tensor:26.04-aocl without MKL;
# the container gets at most 2 CPUs of compute time and make runs with -j2.
set -euo pipefail
REPO=${1:-ttm}
BLAS=${2:-OPENBLAS}
FILTER=${3:-*ThreadSplits*:*LoopBlas*:SplitThreads.*}
CPUS=${CPUS:-0-3}
MEM=${MEM:-4g}
IMAGE=${IMAGE:-tensor:26.04}
NCPU=2
OMP_ENV=${OMP_ENV-}
case $BLAS in
  OPENBLAS) DIR=/usr ;;
  BLIS)     DIR=/opt/aocl ;;
  MKL)      DIR=/usr ;;
esac
nice -n 19 podman run --rm --init --network=none --userns=keep-id --security-opt label=disable \
  --cpus="$NCPU" --memory="$MEM" \
  --volume "$HOME/git/$REPO":/src:ro $IMAGE bash -c "
    set -e
    cp -r /src /tmp/repo && cd /tmp/repo/test && mkdir -p bin build && make -s clean
    taskset -c $CPUS make -s -j$NCPU BLAS_FLAG=$BLAS BLAS_DIR=$DIR GTEST_DIR=/usr GTEST_INC= GTEST_LIB=-lgtest >/tmp/build.log 2>&1 || { grep -E 'error' /tmp/build.log | head -20; exit 1; }
    grep -E 'warning' /tmp/build.log | grep -vE '/opt/aocl|stl_algobase' | sort -u | head -20 || true
    $OMP_ENV taskset -c $CPUS ./bin/main --gtest_filter='$FILTER' 2>&1 | tail -15"
