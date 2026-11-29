# 3D-RTSJ

GPU spatial join for 3D triangle meshes on NVIDIA RT cores (OptiX). Both inputs are kept as dynamic indexes, so objects can be inserted and deleted on either side without rebuilding the whole index.

## Repository layout

| Path | Contents |
|---|---|
| `spatialJoinBatchGAS/` | The system (`mainPaperBatchGAS`): batched GAS grouping, large-object partitioning and culling, edge dedup, incremental insert/delete. `STRUCTURES.md` describes the main data structures. |
| `spatialJoinBatchGAS/scripts/` | Experiment scripts, machine calibration, data preparation. See `scripts/README.md` and `scripts/NEW_MACHINE.md`. |
| `baseline/` | CPU baseline (`cpu_join`, CGAL + OpenMP) and `partition_pieces`. |
| `heldout_data/scripts/` | Generators for the held-out calibration and test scenes. |
| `common/` | `gdt` helper library and third-party headers, from Ingo Wald's OptiX 7 course (see License). |
| `models/kidney_female_left/` | Small sample dataset (HuBMAP reference organ, 26 meshes) for a smoke test. |

## Requirements

- NVIDIA GPU with RT cores (tested on RTX 3090 Ti, 4090, 5090)
- CUDA 12.x (tested with 12.8), OptiX SDK 8.0
- CMake >= 3.5, a C++14 compiler, GLFW 3
- For the CPU baseline: CGAL, Boost (filesystem), Eigen 3, OpenMP

## Build

```bash
export OptiX_INSTALL_DIR=/path/to/optix      # the OptiX SDK root
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release          # add -DRTSJ_CUDA_ARCH=89 to pick the GPU arch by hand
make -j mainPaperBatchGAS cpu_join
```

## Quick test

```bash
cd build
./mainPaperBatchGAS ../models/kidney_female_left/ ../models/kidney_female_left/ 65536 0 5 1
```

Arguments: dataset A folder, dataset B folder (one `.off` mesh per object), launch dimension, then mode flags as used in `scripts/overview.sh`. The expected output on the sample data is `found 122 intersecting pairs out of 676 candidate pairs`. Result pairs are written to `our_pairs.csv` in the current directory.

## Datasets

The full datasets are too large for this repository. They come from public sources:

- **HuBMAP** reference organs: Human Reference Atlas, https://humanatlas.io (CC BY 4.0)
- **MICrONS** neurons and nuclei: https://www.microns-explorer.org
- **FlyWire** neurons (held-out test): https://flywire.ai, fetched with `heldout_data/scripts/flywire_fetch.py`
- **Thingi10K** (held-out test): https://ten-thousand-models.appspot.com

`spatialJoinBatchGAS/scripts/prepare_data.sh` derives the experiment inputs from these.

## Reproducing the experiments

```bash
cd spatialJoinBatchGAS/scripts
./calibrate.sh        # machine constants, once per GPU
./prepare_data.sh     # derived inputs, once
./run_all.sh          # every experiment, or run one script such as ./overview.sh
```

Machine constants for RTX 3090 Ti, 4090 and 5090 are included in `scripts/machine/`.

## License

Apache License 2.0, see `LICENSE`.

Parts of this repository are derived from Ingo Wald's OptiX 7 course (https://github.com/ingowald/optix7course, Apache-2.0) and keep its copyright headers:

- `common/` (`gdt`, `glfWindow`, `3rdParty/`); `common/gdt/cmake/configure_optix.cmake` is modified (no `-use_fast_math`).
- The OptiX setup code of `spatialJoinBatchGAS/`, modified: `util/optix7.h`, `util/CUDABuffer.h`, `main2.cpp`, `device/LaunchParams2.h`, `device/devicePrograms2.cu`, `renderer/pipeline.cpp` and `renderer/SpatialJoinRenderer2.h` (OptiX context, module, program, pipeline and SBT setup), and the two `CMakeLists.txt` files (root and `spatialJoinBatchGAS/`).

The single-file libraries in `common/3rdParty/` (tiny_obj_loader, stb_image, the PLY reader) and GLFW keep their own licenses, stated in their source files.
