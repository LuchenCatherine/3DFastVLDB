# LibRTS update-model benchmark (2026-10-27)

LibRTS (Geng, Lee, Zhang, PPoPP'25), code: https://github.com/RTSpatial/RTSpatial (commit 52509e8),
cloned to ../RTSpatial and built with its own CMake (BUILD_EXAMPLES=ON) for the shader PTX.

- bench_updates.cu: driver over LibRTS's public SpatialIndex API (2D float boxes, uniform, sides <= 0.005,
  as LibRTS's gen_data.sh). Phases: bulk Insert, range-intersects query, single Delete/Update (1 GAS),
  single Insert x U (new GAS each), Delete/Update with many GASes, Optimize(), control (fresh index over
  the same live boxes), batched Delete of 1000. Every query count is checked against a brute-force count.
- build.sh: INC=include_patched OUT=bench_updates_patched ./build.sh builds the patched variant.
- include_patched/: LibRTS headers with two bug fixes (diff -r ../RTSpatial/include include_patched):
  1. utils/bitset.h Init(): resize() keeps old words, so a batch touched by an earlier Delete/Update is
     never reported again and no GAS/IAS refit happens after the first call.
  2. spatial_index.cuh Delete()/Update(): batch id computed as end()-it-1 instead of it-begin()-1,
     refitting the wrong GAS once the index has more than one GAS.
- logs/scale_N.log (unpatched), logs/scale_N_patched.log (patched): N = 1e5, 1e6, 1e7; Q = 1e4; U = 1000; D = 200.
