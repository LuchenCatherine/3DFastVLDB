#!/bin/bash
# Build bench_updates against the LibRTS headers and the shaders compiled by
# LibRTS's own CMake build (RTSpatial/build, BUILD_EXAMPLES=ON).
cd "$(dirname "$0")"
R=../RTSpatial
nvcc -O3 -std=c++17 -arch=sm_89 --expt-extended-lambda --expt-relaxed-constexpr \
  -I${INC:-$R/include} -I$HOME/optix/include \
  -DPTX_ROOT="\"$(realpath $R/build/bin/examples_ptx)\"" \
  bench_updates.cu -o ${OUT:-bench_updates} -lcuda
